"""消息与工具的数据模型。

对应 pi 的 `ai/src/types.ts`（LLM 层消息）和 `agent/src/types.ts:424-446`（工具返回值）。
v1 只保留评测需要的字段：没有图片块、没有 system 消息里的工具变化声明（工具集固定，见 pi-core-design §2.6）。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Literal

# pi `ai/src/types.ts:513`。pending / deferred 是 pi 内部的流式状态，非流式实现用不到。
StopReason = Literal["stop", "toolUse", "length", "error", "aborted"]


def now_ms() -> int:
    return int(time.time() * 1000)


# ---- 内容块 ----


@dataclass(kw_only=True)
class TextContent:
    text: str
    type: Literal["text"] = "text"


@dataclass(kw_only=True)
class ThinkingContent:
    thinking: str
    type: Literal["thinking"] = "thinking"


@dataclass(kw_only=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    # 参数 JSON 解析失败时的原因。pi 在 validateToolArguments 里据此报错（ai/src/utils/validation.ts:55-57）。
    arguments_error: str | None = None
    type: Literal["toolCall"] = "toolCall"


AssistantContent = TextContent | ThinkingContent | ToolCall


# ---- 消息 ----


@dataclass(kw_only=True)
class Usage:
    input: int = 0  # 未命中缓存的输入 token
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    reasoning: int = 0  # 包含在 output 里，单独记一份
    total_tokens: int = 0


@dataclass(kw_only=True)
class UserMessage:
    content: str
    timestamp: int = field(default_factory=now_ms)
    role: Literal["user"] = "user"


@dataclass(kw_only=True)
class AssistantMessage:
    content: list[AssistantContent]
    stop_reason: StopReason
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    error_message: str | None = None
    raw_stop_reason: str | None = None  # provider 原始的 finish_reason
    # 一次请求的墙钟耗时。pi 的消息里没有这个字段；轨迹要记录每一步耗时，所以加上。
    duration_ms: int | None = None
    timestamp: int = field(default_factory=now_ms)
    role: Literal["assistant"] = "assistant"

    def tool_calls(self) -> list[ToolCall]:
        return [c for c in self.content if isinstance(c, ToolCall)]


@dataclass(kw_only=True)
class ToolResultMessage:
    tool_call_id: str
    tool_name: str
    content: list[TextContent]
    is_error: bool
    details: Any = None  # 只给日志/轨迹，不发给模型
    duration_ms: int | None = None
    timestamp: int = field(default_factory=now_ms)
    role: Literal["toolResult"] = "toolResult"


Message = UserMessage | AssistantMessage | ToolResultMessage


def to_dict(obj: Any) -> Any:
    """消息/事件转成可 JSON 序列化的结构，轨迹落盘用。"""
    return asdict(obj)


# ---- 工具 ----


@dataclass(kw_only=True)
class ToolResult:
    """工具函数的返回值（pi agent/src/types.ts:424-446）。

    content 是唯一进入上下文的部分；details 只给日志。
    """

    content: list[TextContent]
    details: Any = None
    is_error: bool = False
    terminate: bool = False


# execute(tool_call_id, args) -> ToolResult。抛异常 = 把异常消息作为错误结果报给模型（pi-core-design §1.3）。
ToolExecute = Callable[[str, dict[str, Any]], Awaitable[ToolResult]]


@dataclass(kw_only=True)
class AgentTool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    execute: ToolExecute


# ---- 请求上下文 ----


@dataclass(kw_only=True)
class Context:
    """一次模型请求的上下文：系统提示 + 消息 + 工具（pi ai/src/types.ts:817-821）。

    放在这里而不是 loop.py：模型客户端只依赖数据，不依赖 loop（pi 的依赖方向是 agent → ai）。
    pi 另有 agent 层的 AgentContext（agent/src/types.ts:514），消息里可以有 compactionSummary 等自定义类型，
    loop 在请求前用 convertToLlm 转成这里的 Context（agent-loop.ts:397-406）。v1 没有自定义消息，两者相同，
    所以只有这一个类型；移植 compaction 时再拆出 agent 层的消息类型和转换函数。
    """

    system_prompt: str
    messages: list[Message]
    tools: list[AgentTool]
