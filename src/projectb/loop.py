"""纯 agent loop：发请求 → 收回复 → 执行工具 → 决定是否再发。

对应 pi `agent/src/agent-loop.ts`。loop 不懂沙箱、不懂轨迹文件、不懂评测，只通过三样东西和外界交互：
- `stream_fn`：发一次模型请求，返回一条 AssistantMessage（provider 错误也作为 stop_reason="error" 的消息返回，不抛异常）；
- `finish_turn`：每轮结束时的钩子，返回 "end" 让 loop 停下（最大步数就靠它实现，放在调用方）；
- `emit`：事件流（pi-core-design §2.8），轨迹在调用方订阅这里落盘。

相对 pi 的删减（都是为人机交互服务的部分）：
- 没有 steering / follow-up 队列，也就没有外层 while 和 explicitContinuation（agent-loop.ts:185, 304-323）；
- 没有 prepareNextTurn / prepareRequest / transformContext 钩子（compaction 进来时再加 prepareNextTurn）；
- 没有 beforeToolCall 钩子，没有工具列表变化的 system 消息（工具集固定）；
  afterToolCall 只留评测用到的部分：可以替换结果的 content（作业页脚用，见 tools/jobs.py）；
- 没有 abort 信号：评测里的“中止”只有整题超时一种，由调用方取消整个协程实现（见 tbench.py）。
  被取消时正在执行的工具补发一条带 interrupted 的 tool_execution_end（只进轨迹），pi 由工具响应 abort 信号返回结果。
相对 pi 的行为差异：
- 工具串行执行。pi 默认并行、结果按原顺序回填（agent-loop.ts:592-660）。v3 讨论后决定不做并行（12-07）：
  v1 一轮多个调用共 484 次，理想并行（每组总耗时减最长）合计只省 151 秒（0.27%）。
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal

from .types import (
    AssistantMessage,
    Context,
    Message,
    TextContent,
    ToolCall,
    ToolResult,
    ToolResultMessage,
)
from .validation import validate_tool_arguments

Event = dict[str, Any]
EventSink = Callable[[Event], None]


@dataclass(kw_only=True)
class TurnResult:
    """一轮结束时交给 finish_turn 的信息（pi 的 PrepareNextTurnContext）。"""

    message: AssistantMessage
    tool_results: list[ToolResultMessage]
    context: Context
    new_messages: list[Message]


@dataclass(kw_only=True)
class AfterToolCall:
    """交给 after_tool_call 的信息（pi 的 AfterToolCallContext，agent/src/types.ts:119-132，只留用得到的字段）。"""

    tool_call: ToolCall
    result: ToolResult
    is_error: bool


StreamFn = Callable[[Context], Awaitable[AssistantMessage]]
FinishTurn = Callable[[TurnResult], Awaitable[Literal["end"] | None]]
# 返回新的 content 替换结果的 content，返回 None 不改（pi 的 AfterToolCallResult 只留 content）。
AfterToolCallHook = Callable[[AfterToolCall], Awaitable[list[TextContent] | None]]


@dataclass(kw_only=True)
class LoopConfig:
    stream_fn: StreamFn
    finish_turn: FinishTurn | None = None
    after_tool_call: AfterToolCallHook | None = None


@dataclass
class _Finalized:
    tool_call: ToolCall
    result: ToolResult
    is_error: bool
    duration_ms: int | None = None


async def run_agent_loop(
    prompts: list[Message],
    context: Context,
    config: LoopConfig,
    emit: EventSink,
) -> list[Message]:
    """把 prompts 追加进上下文并运行到停止，返回本次 run 新增的全部消息（agent-loop.ts:111-135）。

    context.messages 会被原地追加，调用方可以在 loop 结束后直接拿它当完整对话。
    """
    new_messages: list[Message] = list(prompts)
    context.messages.extend(prompts)

    emit({"type": "agent_start"})
    emit({"type": "turn_start"})
    for message in prompts:
        emit({"type": "message_start", "message": message})
        emit({"type": "message_end", "message": message})

    await _run_loop(context, new_messages, config, emit)
    return new_messages


async def continue_agent_loop(context: Context, config: LoopConfig, emit: EventSink) -> list[Message]:
    """不加新消息，从现有上下文接着跑（agent-loop.ts:137-160）。会话层重试时用：拿掉出错的回复后从这里继续。"""
    if not context.messages:
        raise ValueError("Cannot continue: no messages in context")
    if isinstance(context.messages[-1], AssistantMessage):
        raise ValueError("Cannot continue from message role: assistant")

    new_messages: list[Message] = []
    emit({"type": "agent_start"})
    emit({"type": "turn_start"})
    await _run_loop(context, new_messages, config, emit)
    return new_messages


async def _run_loop(
    context: Context,
    new_messages: list[Message],
    config: LoopConfig,
    emit: EventSink,
) -> None:
    """对应 agent-loop.ts:172-330 的内层循环。

    停止条件（任一满足即停）：
    1. 模型返回 error / aborted —— 硬退出；
    2. finish_turn 返回 "end"；
    3. 本轮没有工具调用；
    4. 本轮所有工具结果都带 terminate=True。
    注意“模型说完了（stop）”不等于停止：只看有没有工具调用。
    """
    first_turn = True
    has_more_tool_calls = True

    while has_more_tool_calls:
        if not first_turn:
            emit({"type": "turn_start"})
        first_turn = False

        message = await _request_assistant(context, config, emit)
        new_messages.append(message)

        if message.stop_reason in ("error", "aborted"):
            turn = TurnResult(message=message, tool_results=[], context=context, new_messages=new_messages)
            if config.finish_turn:
                await config.finish_turn(turn)
            emit({"type": "turn_end", "message": message, "tool_results": []})
            emit({"type": "agent_end", "messages": new_messages})
            return

        tool_calls = message.tool_calls()
        tool_results: list[ToolResultMessage] = []
        has_more_tool_calls = False
        if tool_calls:
            # stop_reason == "length"：输出被 token 上限截断，工具参数可能残缺，一律不执行（agent-loop.ts:273-279）。
            if message.stop_reason == "length":
                batch, terminate = _fail_tool_calls_from_truncated_message(tool_calls, emit)
            else:
                batch, terminate = await _execute_tool_calls_sequential(context, config, tool_calls, emit)
            tool_results.extend(batch)
            has_more_tool_calls = not terminate
            for result in tool_results:
                context.messages.append(result)
                new_messages.append(result)

        turn = TurnResult(message=message, tool_results=tool_results, context=context, new_messages=new_messages)
        decision = await config.finish_turn(turn) if config.finish_turn else None
        emit({"type": "turn_end", "message": message, "tool_results": tool_results})
        if decision == "end":
            break

    emit({"type": "agent_end", "messages": new_messages})


async def _request_assistant(context: Context, config: LoopConfig, emit: EventSink) -> AssistantMessage:
    """一次模型请求（agent-loop.ts:390-479 的非流式版本）。

    pi 流式收回复，先插入“部分消息”再逐步替换，并发 message_update；这里一次拿到完整消息，
    只发 message_start / message_end。评测没有界面消费中间态，流式不是 v1 的需要。
    """
    message = await config.stream_fn(context)
    context.messages.append(message)
    emit({"type": "message_start", "message": message})
    emit({"type": "message_end", "message": message})
    return message


def _error_result(text: str) -> ToolResult:
    return ToolResult(content=[TextContent(text=text)], details={})


def _fail_tool_calls_from_truncated_message(
    tool_calls: list[ToolCall], emit: EventSink
) -> tuple[list[ToolResultMessage], bool]:
    """agent-loop.ts:488-513：为每个调用生成错误结果，让模型重发。"""
    messages: list[ToolResultMessage] = []
    for tool_call in tool_calls:
        emit(_tool_start_event(tool_call))
        finalized = _Finalized(
            tool_call=tool_call,
            result=_error_result(
                f'Tool call "{tool_call.name}" was not executed: the response hit the output token limit, '
                "so its arguments may be truncated. Re-issue the tool call with complete arguments."
            ),
            is_error=True,
        )
        emit(_tool_end_event(finalized))
        messages.append(_emit_tool_result_message(finalized, emit))
    return messages, False


async def _execute_tool_calls_sequential(
    context: Context, config: LoopConfig, tool_calls: list[ToolCall], emit: EventSink
) -> tuple[list[ToolResultMessage], bool]:
    """agent-loop.ts:540-590。每个 tool_call 无论走哪条路径都恰好产出一条结果。"""
    finalized_calls: list[_Finalized] = []
    messages: list[ToolResultMessage] = []
    for tool_call in tool_calls:
        emit(_tool_start_event(tool_call))
        started = time.perf_counter()
        try:
            finalized = await _run_tool_call(context, config, tool_call)
        except asyncio.CancelledError as cancel:
            # 整题超时取消了正在执行的工具：轨迹里补一条结束事件（带上工具挂在取消上的部分输出），再继续往上传。
            # 不进上下文：loop 到此为止，模型不会再看到它。
            emit(
                {
                    **_tool_end_event(
                        _Finalized(
                            tool_call,
                            _error_result(getattr(cancel, "partial_output", "")),
                            True,
                            round((time.perf_counter() - started) * 1000),
                        )
                    ),
                    "interrupted": True,
                }
            )
            raise
        emit(_tool_end_event(finalized))
        messages.append(_emit_tool_result_message(finalized, emit))
        finalized_calls.append(finalized)
    terminate = bool(finalized_calls) and all(f.result.terminate for f in finalized_calls)
    return messages, terminate


async def _run_tool_call(context: Context, config: LoopConfig, tool_call: ToolCall) -> _Finalized:
    """准备（agent-loop.ts:708-779）+ 执行（agent-loop.ts:824-860）+ afterToolCall（agent-loop.ts:862-913）。"""
    tool = next((t for t in context.tools if t.name == tool_call.name), None)
    if tool is None:
        return _Finalized(tool_call, _error_result(f"Tool {tool_call.name} not found"), True)

    try:
        args = validate_tool_arguments(tool, tool_call)
    except Exception as error:  # noqa: BLE001 —— 校验失败也是给模型看的结果
        return _Finalized(tool_call, _error_result(str(error)), True)

    started = time.perf_counter()
    try:
        result = await tool.execute(tool_call.id, args)
        is_error = result.is_error
    except Exception as error:  # noqa: BLE001 —— 工具抛异常 = 报错给模型（pi-core-design §1.3）
        result, is_error = _error_result(str(error)), True
    duration_ms = round((time.perf_counter() - started) * 1000)
    # pi 的 durationMs 也不含 afterToolCall 的时间（agent-loop.ts:908-912 用的是 executed.durationMs）。
    if config.after_tool_call:
        try:
            content = await config.after_tool_call(AfterToolCall(tool_call=tool_call, result=result, is_error=is_error))
        except Exception as error:  # noqa: BLE001 —— 照 pi：钩子出错时结果换成错误（agent-loop.ts:902-905）
            result, is_error = _error_result(str(error)), True
        else:
            if content is not None:
                result = ToolResult(content=content, details=result.details, is_error=result.is_error, terminate=result.terminate)
    return _Finalized(tool_call, result, is_error, duration_ms)


def _tool_start_event(tool_call: ToolCall) -> Event:
    return {
        "type": "tool_execution_start",
        "tool_call_id": tool_call.id,
        "tool_name": tool_call.name,
        "args": tool_call.arguments,
    }


def _tool_end_event(finalized: _Finalized) -> Event:
    event: Event = {
        "type": "tool_execution_end",
        "tool_call_id": finalized.tool_call.id,
        "tool_name": finalized.tool_call.name,
        "result": finalized.result,
        "is_error": finalized.is_error,
    }
    if finalized.duration_ms is not None:
        event["duration_ms"] = finalized.duration_ms
    return event


def _emit_tool_result_message(finalized: _Finalized, emit: EventSink) -> ToolResultMessage:
    message = ToolResultMessage(
        tool_call_id=finalized.tool_call.id,
        tool_name=finalized.tool_call.name,
        content=finalized.result.content,
        details=finalized.result.details,
        is_error=finalized.is_error,
        duration_ms=finalized.duration_ms,
    )
    emit({"type": "message_start", "message": message})
    emit({"type": "message_end", "message": message})
    return message
