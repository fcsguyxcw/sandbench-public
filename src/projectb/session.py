"""会话层：loop 外面的一圈，目前只有自动重试。

对应 pi `coding-agent/src/core/agent-session.ts` 的外圈循环（pi-core-design §2.9）：
loop 因 provider 的瞬时错误结束时，把出错的回复从模型可见的上下文里拿掉，退避后从现有上下文接着跑。
- 次数和退避照 pi 的默认设置（settings-defaults.ts:18-26，ai/src/utils/retry.ts:191-195）：
  最多重试 3 次，延迟 2s / 4s / 8s，单次最多 60s；
- 计数照 agent-session.ts:1248-1255：只要收到一条没出错的回复，计数就清零，
  所以“连续 3 次都失败”才放弃，一次 run 里隔很久的两次断开各自有完整的重试额度；
- 哪些错误可以重试，照 ai/src/utils/retry.ts 的 isRetryableAssistantError，按错误文案匹配。

相对 pi 的删减：
- 不判上下文溢出（agent-session.ts:3883-3887）：没有 compaction 接手；DeepSeek 的溢出报错是 400，本来就不在可重试的文案里。
- pi 把出错的回复留在原始历史里、只是不发给模型；这里直接从上下文删掉，原文留在轨迹里（retry 事件之前的 message_end）。
"""

from __future__ import annotations

import asyncio
import re
from typing import Awaitable, Callable

from .loop import EventSink, LoopConfig, continue_agent_loop, run_agent_loop
from .types import AssistantMessage, Context, Message

MAX_RETRIES = 3
BASE_DELAY_S = 2.0
MAX_DELAY_S = 60.0


def _pattern(parts: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(parts), re.IGNORECASE)


# ai/src/utils/retry.ts:7-35，原样照搬（各家的配额、账单类报错：等几小时才会恢复，重试没用）。
_NON_RETRYABLE = _pattern([
    "GoUsageLimitError",
    "FreeUsageLimitError",
    "Monthly usage limit reached",
    "available balance",
    "insufficient_quota",
    "out of budget",
    "quota exceeded",
    "billing",
    "subscription_sharing_usage_limit_exceeded",
    "subscription_sharing_workplace_individual_usage_limit_exceeded",
    r'"code"\s*:\s*"?1308(?![0-9])',
])

# ai/src/utils/retry.ts:37-168，原样照搬。我们的客户端只会产生其中的状态码、"internal error"、
# "Network error"（llm.py 给传输层异常加的前缀）和超时这几类，其余是 pi 为别的 provider 收集的文案，
# 留着不影响行为，删掉反而要逐条论证。
_RETRYABLE = _pattern([
    "overloaded",
    "server_busy",
    "servers are currently busy",
    "currently experiencing high demand",
    "model is at capacity",
    "admission ceiling",
    "rate.?limit",
    "too many requests",
    "rate increased too quickly",
    "(?<![a-z0-9])(?:429|500|502|503|504|520|524|525)(?![a-z0-9])",
    "service.?(?:is.?)?(?:temporarily.?)?unavailable",
    "provider.?(?:is.?)?temporarily.?unavailable",
    "server.?error",
    "internal.?error",
    "provider.?returned.?(?:an.?)?error",
    r'"type"\s*:\s*"api_error"',
    "exceeded request buffer limit while retrying upstream",
    "unable to forward upstream",
    "upstream.?request.?failed",
    "upstream_stream_read_error",
    "stream was interrupted",
    "http/?2 stream failed",
    "network.?error",
    "connection.?error",
    "connection.?refused",
    "connection.?lost",
    "connection.?closed",
    "other side closed",
    "fetch failed",
    r"request to \S+ failed, reason:",
    "getaddrinfo",
    "(?<![a-z0-9_])(?:ECONNRESET|ECONNABORTED|ECONNREFUSED|ETIMEDOUT|EPIPE)(?![a-z0-9_])",
    "connection reset by peer",
    "ENOTFOUND",
    "EAI_AGAIN",
    "upstream.?connect",
    "reset before headers",
    "socket hang up",
    "socket connection was closed",
    "timed? out",
    "timeout",
    "terminated",
    "websocket.?closed",
    "websocket.?error",
    "websocket.?connection.?limit.?reached",
    "ended without",
    "stream ended before message_stop",
    "stream ended before a terminal response event",
    "http2 request did not get a response",
    "provider finish_reason: error",
    "provider stopped with: error",
    "returned an empty response",
    "stopped before completing the response",
    "stream disconnected before completion",
    "cut short after the reply had begun",
    "ended the response before it was complete",
    "connection to the provider was reset",
    "reported a failure while generating the response",
    "pending stream has been canceled",
    "retry delay",
    "you can retry your request",
    "try your request again",
    "please retry your request",
    "repeat the request later",
    "ResourceExhausted",
    "subscription_sharing_usage_unavailable",
    "subscription_sharing_user_unavailable",
])


_HTTP_STATUS = re.compile(r"(\d{3}) ")


def is_retryable(message: AssistantMessage) -> bool:
    """ai/src/utils/retry.ts:315-320，加一条：HTTP 错误先看状态码。

    我们的客户端把 HTTP 错误写成 "<状态码> <响应体原文>"（llm.py）。pi 的正则扫整条文案，响应体里碰巧出现
    "500"、"timeout" 之类的词（例如 400 报 "max_tokens must be <= 500"），4xx 就会被当成可重试。
    pi 的文案经过 normalizeProviderError 整理，没有这个问题；我们没移植那一步，所以 4xx 直接按状态码判：
    只有 408（请求超时）和 429（限流）可以重试。
    """
    if message.stop_reason != "error" or not message.error_message:
        return False
    status = _HTTP_STATUS.match(message.error_message)
    if status and 400 <= int(status.group(1)) < 500 and int(status.group(1)) not in (408, 429):
        return False
    if _NON_RETRYABLE.search(message.error_message):
        return False
    return bool(_RETRYABLE.search(message.error_message))


def retry_delay_s(attempt: int) -> float:
    """ai/src/utils/retry.ts:191-195，attempt 从 1 开始。"""
    return min(BASE_DELAY_S * 2 ** max(0, attempt - 1), MAX_DELAY_S)


Sleep = Callable[[float], Awaitable[None]]


async def run_session(
    prompts: list[Message],
    context: Context,
    config: LoopConfig,
    emit: EventSink,
    sleep: Sleep = asyncio.sleep,
) -> None:
    """跑完一次任务：loop 结束后，最后一条回复是可重试的错误、且连续失败没超过 MAX_RETRIES 次，就退避后接着跑。

    放弃时出错的回复留在上下文末尾，调用方照旧据此判 model_error。
    """
    await run_agent_loop(prompts, context, config, emit)
    attempt = 0
    successes_at_last_retry = 0
    while True:
        last = context.messages[-1]
        if not isinstance(last, AssistantMessage) or last.stop_reason != "error":
            if attempt > 0:
                emit({"type": "retry_end", "success": True, "attempt": attempt})
            return
        # 重试过的出错回复都已删掉，所以末尾这条错误之前的 assistant 回复都是成功的；
        # 比上次重试时多了，说明中间成功过：上一段重试成功收尾，计数清零（agent-session.ts:1248-1255）。
        successes = sum(isinstance(m, AssistantMessage) for m in context.messages[:-1])
        if successes > successes_at_last_retry and attempt > 0:
            emit({"type": "retry_end", "success": True, "attempt": attempt})
            attempt = 0
        if not is_retryable(last) or attempt >= MAX_RETRIES:
            if attempt > 0:
                emit({"type": "retry_end", "success": False, "attempt": attempt, "error": last.error_message})
            return
        attempt += 1
        successes_at_last_retry = successes
        delay = retry_delay_s(attempt)
        emit({"type": "retry", "attempt": attempt, "max_attempts": MAX_RETRIES, "delay_s": delay, "error": last.error_message})
        context.messages.pop()
        await sleep(delay)
        await continue_agent_loop(context, config, emit)
