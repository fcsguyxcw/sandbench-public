"""按 DeepSeek 官方价格估算一次运行的 API 花费（价格来源与日期见 docs/BENCHMARK.md）。

按每条 assistant 消息的时间戳区分高峰和非高峰：高峰是工作日（周一到周五，按 UTC 算）UTC 01:00–04:00 和 06:00–10:00，价格翻倍。
这是估算，不是账单：DeepSeek 按请求到达时间计价，这里用的是响应返回时的时间戳，跨过时段边界的请求可能算错一档。
"""

from __future__ import annotations

from datetime import datetime, timezone

from .types import AssistantMessage

# 美元 / 百万 token，非高峰价。
PRICES: dict[str, dict[str, float]] = {
    "deepseek-flash": {"cache_hit": 0.003, "cache_miss": 0.15, "output": 0.6},
}
PEAK_MULTIPLIER = 2.0
_PEAK_HOURS = set(range(1, 4)) | set(range(6, 10))


def is_peak(timestamp_ms: int) -> bool:
    t = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
    return t.weekday() < 5 and t.hour in _PEAK_HOURS


def message_cost(model: str, message: AssistantMessage) -> float:
    """一条 assistant 消息的花费（美元）。未知模型直接报错，不默默记 0。"""
    if model not in PRICES:
        raise KeyError(f"no price for model {model!r}; add it to projectb.pricing.PRICES")
    p = PRICES[model]
    u = message.usage
    cost = (u.cache_read * p["cache_hit"] + (u.input + u.cache_write) * p["cache_miss"] + u.output * p["output"]) / 1e6
    return cost * (PEAK_MULTIPLIER if is_peak(message.timestamp) else 1.0)


def run_cost(model: str, messages: list) -> float:
    return sum(message_cost(model, m) for m in messages if isinstance(m, AssistantMessage))
