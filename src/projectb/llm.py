"""OpenAI 兼容 Chat Completions 客户端。

对应 pi `ai/src/api/openai-completions.ts`。在边界处把 provider 的响应转成统一的 AssistantMessage：
- finish_reason 按 pi 的 mapStopReason 映射（openai-completions.ts:1505-1529）；
- 网络 / HTTP / provider 错误不抛异常，作为 stop_reason="error" 的消息返回（openai-completions.ts:631-645）；
- usage 按 parseChunkUsage 拆分缓存命中（openai-completions.ts:1456-1497）。

相对 pi 的差异：
- 非流式请求（stream=false）。pi 流式接收，以便界面逐字显示；评测不需要。
- 只实现 DeepSeek 这一种兼容细节（detectCompat 里 isDeepSeek 的那几项，openai-completions.ts:1554-1620）：
  用 max_tokens 字段、thinking 参数格式、assistant 消息必须带 reasoning_content。
- HTTP 错误文案是 "<状态码> <响应体>"，没有移植 pi 的 normalizeProviderError 对各家错误体的解析。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .types import (
    AgentTool,
    AssistantContent,
    AssistantMessage,
    Context,
    Message,
    StopReason,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)


def map_stop_reason(reason: str | None) -> tuple[StopReason, str | None]:
    """openai-completions.ts:1505-1529。"""
    if reason is None:
        return "stop", None
    if reason in ("stop", "end"):
        return "stop", None
    if reason == "length":
        return "length", None
    if reason in ("function_call", "tool_calls"):
        return "toolUse", None
    if reason == "content_filter":
        return "error", "Provider finish_reason: content_filter"
    if reason == "network_error":
        return "error", "Provider finish_reason: network_error"
    return "error", f"Provider finish_reason: {reason}"


def parse_usage(raw: dict[str, Any]) -> Usage:
    """openai-completions.ts:1456-1497。DeepSeek 的缓存命中在 prompt_cache_hit_tokens。"""
    prompt_tokens = raw.get("prompt_tokens") or 0
    details = raw.get("prompt_tokens_details") or {}
    cache_read = details.get("cached_tokens")
    if cache_read is None:
        cache_read = raw.get("prompt_cache_hit_tokens")
    if cache_read is None:
        cache_read = raw.get("cached_tokens") or 0
    cache_write = details.get("cache_write_tokens") or 0
    input_tokens = max(0, prompt_tokens - cache_read - cache_write)
    output = raw.get("completion_tokens") or 0
    reasoning = (raw.get("completion_tokens_details") or {}).get("reasoning_tokens") or raw.get(
        "reasoning_tokens"
    ) or 0
    return Usage(
        input=input_tokens,
        output=output,
        cache_read=cache_read,
        cache_write=cache_write,
        reasoning=reasoning,
        total_tokens=input_tokens + output + cache_read + cache_write,
    )


def convert_messages(system_prompt: str, messages: list[Message]) -> list[dict[str, Any]]:
    """消息 → Chat Completions 的 messages 参数（openai-completions.ts:1180-1380 的子集）。"""
    params: list[dict[str, Any]] = []
    if system_prompt:
        params.append({"role": "system", "content": system_prompt})

    for msg in messages:
        if isinstance(msg, UserMessage):
            params.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AssistantMessage):
            out: dict[str, Any] = {"role": "assistant", "content": None}
            text = "".join(c.text for c in msg.content if isinstance(c, TextContent) and c.text.strip())
            if text:
                out["content"] = text
            thinking = [c.thinking for c in msg.content if isinstance(c, ThinkingContent) and c.thinking.strip()]
            # DeepSeek 要求带工具的对话里，每条 assistant 消息都回传 reasoning_content，缺了返回 400
            # （requiresReasoningContentOnAssistantMessages，openai-completions.ts:1303-1307）。
            out["reasoning_content"] = "\n".join(thinking)
            tool_calls = msg.tool_calls()
            if tool_calls:
                out["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                    }
                    for tc in tool_calls
                ]
            # 没有内容也没有工具调用的 assistant 消息（例如报错的回复）不发，provider 会拒绝（openai-completions.ts:1308-1320）。
            if out["content"] is None and "tool_calls" not in out:
                continue
            params.append(out)
        elif isinstance(msg, ToolResultMessage):
            text = "\n".join(c.text for c in msg.content)
            params.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": text if text.strip() else "(no tool output)",
                }
            )
        else:
            raise TypeError(f"unknown message type: {type(msg).__name__}")
    return params


def tool_declarations(tools: list[AgentTool]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


def parse_tool_call(raw: dict[str, Any]) -> ToolCall:
    function = raw.get("function") or {}
    raw_args = function.get("arguments") or ""
    arguments: dict[str, Any] = {}
    arguments_error: str | None = None
    if raw_args.strip():
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as error:
            # pi 用“尽力修复”的流式 JSON 解析器；非流式拿到的是完整字符串，解析失败就如实报给模型。
            arguments_error = f"arguments are not valid JSON ({error.msg} at position {error.pos})"
        else:
            if isinstance(parsed, dict):
                arguments = parsed
            else:
                arguments_error = f"arguments must be a JSON object, got {type(parsed).__name__}"
    return ToolCall(id=raw.get("id") or "", name=function.get("name") or "", arguments=arguments, arguments_error=arguments_error)


def parse_response(body: dict[str, Any], model: str) -> AssistantMessage:
    choices = body.get("choices") or []
    if not choices:
        return AssistantMessage(
            content=[], stop_reason="error", model=model, error_message=f"Response has no choices: {json.dumps(body)[:2000]}"
        )
    choice = choices[0]
    raw_message = choice.get("message") or {}
    content: list[AssistantContent] = []
    # thinking 块在 text 前面（openai-completions.ts:503-505）。
    reasoning = raw_message.get("reasoning_content") or raw_message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        content.append(ThinkingContent(thinking=reasoning))
    text = raw_message.get("content")
    if isinstance(text, str) and text:
        content.append(TextContent(text=text))
    for raw_call in raw_message.get("tool_calls") or []:
        content.append(parse_tool_call(raw_call))

    raw_stop = choice.get("finish_reason")
    stop_reason, error_message = map_stop_reason(raw_stop)
    usage = parse_usage(body["usage"]) if body.get("usage") else Usage()
    return AssistantMessage(
        content=content,
        stop_reason=stop_reason,
        usage=usage,
        model=body.get("model") or model,
        error_message=error_message,
        raw_stop_reason=raw_stop,
    )


@dataclass(kw_only=True)
class ModelConfig:
    base_url: str
    api_key: str
    model: str
    # DeepSeek：thinking 模式 + reasoning_effort（low / high / max）。None 表示关闭 thinking。
    reasoning_effort: str | None = "high"
    max_tokens: int | None = None
    request_timeout_s: float = 600.0


class ChatCompletionsClient:
    def __init__(self, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None):
        self.config = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=config.request_timeout_s,
            transport=transport,
            headers={"Authorization": f"Bearer {config.api_key}"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def build_params(self, context: Context) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.config.model,
            "messages": convert_messages(context.system_prompt, context.messages),
            "stream": False,
        }
        if context.tools:
            params["tools"] = tool_declarations(context.tools)
        if self.config.max_tokens is not None:
            params["max_tokens"] = self.config.max_tokens
        # openai-completions.ts:850-858（thinkingFormat == "deepseek"）
        if self.config.reasoning_effort:
            params["thinking"] = {"type": "enabled"}
            params["reasoning_effort"] = self.config.reasoning_effort
        else:
            params["thinking"] = {"type": "disabled"}
        return params

    async def complete(self, context: Context) -> AssistantMessage:
        """一次请求。任何失败都返回 stop_reason="error" 的消息，不抛异常。"""
        started = time.perf_counter()
        try:
            response = await self._client.post("/chat/completions", json=self.build_params(context))
            if response.status_code >= 400:
                message = AssistantMessage(
                    content=[],
                    stop_reason="error",
                    model=self.config.model,
                    error_message=f"{response.status_code} {response.text}",
                )
            else:
                message = parse_response(response.json(), self.config.model)
        except (httpx.HTTPError, json.JSONDecodeError) as error:
            message = AssistantMessage(
                content=[],
                stop_reason="error",
                model=self.config.model,
                error_message=_exception_text(error),
            )
        message.duration_ms = round((time.perf_counter() - started) * 1000)
        return message


def _exception_text(error: Exception) -> str:
    """传输层异常（断开、超时、连不上）加上 "Network error: " 前缀，其余照原样。

    会话层按错误文案判断能不能重试（session.py，照 pi 的 retry.ts）。pi 的 Node 客户端断开时文案里带
    "terminated"、"ECONNRESET" 之类的词；httpx 的异常文案常常是空的，v1 的 4 次断开全是 "ReadError: "，
    pi 的规则一个都认不出来。它们确实是网络错误，标明之后 pi 的 "network.?error" 就能匹配上。
    """
    text = f"{type(error).__name__}: {error}"
    if isinstance(error, httpx.TransportError):
        return f"Network error: {text}"
    return text
