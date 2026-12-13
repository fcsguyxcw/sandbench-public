"""效率指标：从一条轨迹里算出时间花在哪、命令有多慢、出了多少错。

正确率已经被模型能力和题目缺陷卡住（见 docs/RESULTS.md 的 v1 失败归类），迭代 agent 还要看效率。
API 花费很低（v1 单题约 $0.02），真正的成本是云主机的墙钟时间，所以这里以秒为主。

时间来自轨迹里已有的两个字段（trajectory.py）：
- assistant 消息的 duration_ms：一次模型请求的耗时；
- tool_execution_end 的 duration_ms：一次工具执行的耗时。
v1 的工具是串行执行的，所以工具秒可以直接相加。两者之和比 agent_seconds 略小，差的是 loop 自身的开销。

整题超时（agent_timeout）时，正在跑的那条命令或那次模型请求被取消，没有结束事件。
它花掉的时间 = agent_timeout 事件的时刻 - 前一个事件的时刻，按当时在跑的是什么记到工具秒或模型秒：
上一条 assistant 消息里还有工具调用没等到 tool_execution_end，就是命令；否则是模型请求。
这条被打断的命令也算一次工具调用和一次命令超时。v1 的 13 次整题超时里，这样漏记的约 2,700 秒。
2026-12-04 之后的轨迹里，loop 会给被打断的命令补发一条带 interrupted 的结束事件，直接按它计，这里的补记只对旧轨迹起作用。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .trajectory import TIMEOUT_RE, result_text

# 超过这个秒数的单条命令记为长命令。v1 三次全量里有 53 条（19 / 18 / 16），最长 600 秒，largest-eigenval 一条就吃掉 428 秒。
LONG_CALL_SECONDS = 120.0


@dataclass(kw_only=True)
class TraceStats:
    model_seconds: float = 0.0
    tool_seconds: float = 0.0
    max_tool_seconds: float = 0.0
    tool_calls: int = 0
    tool_errors: int = 0  # 含非零退出码和命令超时（bash 工具把两者都标成 is_error，照 pi）
    tool_timeouts: int = 0  # bash 的 timeout 参数到点，命令被杀
    long_tool_calls: int = 0
    # v2 各项改动的直接指标（内部实验记录 第 2 步 12-04）：一个版本带多项改动，靠这些数分别归因。
    retries: int = 0  # 会话层重试了几次
    backgrounded: int = 0  # 命令到软超时转入后台
    empty_timeouts: int = 0  # 命令超时，除了超时提示什么都没返回（v1 新基线 18 次超时里有 12 次）
    exit_127: int = 0  # command not found（环境探测针对的）
    edit_calls: int = 0
    edit_errors: int = 0
    heredoc_chars: int = 0  # bash 命令里 heredoc 正文的字符数（edit 针对的整文件重写）
    output_tokens: int = 0
    # v3 各项改动的直接指标（内部实验记录 第 2 步 12-07）。
    sleep_waits: int = 0  # bash 命令里有 `sleep N`（作业层针对的固定时长等待）
    sleep_wait_seconds: float = 0.0
    background_requested: int = 0  # bash 带 background: true
    job_calls: int = 0
    job_waits: int = 0
    job_wait_seconds: float = 0.0
    job_notices: int = 0  # 工具结果末尾附了作业页脚
    job_delivered: int = 0  # 页脚里交付的已结束作业
    opening_listings: int = 0  # 前 2 轮里以 ls / find / tree 开头的 bash 命令（工作区快照针对的）
    opening_seconds: float = 0.0  # 从开始到第 4 轮开始（不足 4 轮时到最后一个事件）：前 3 轮的耗时
    long_thinking_turns: int = 0  # 耗时不少于 LONG_MODEL_SECONDS 的模型请求（工作方法针对的）
    long_thinking_seconds: float = 0.0


# 长思考轮的门槛。v2 每批超过 10 秒的请求约 120 次，占模型时间约 45%。
LONG_MODEL_SECONDS = 10.0
OPENING_TURNS = 3

_SLEEP = re.compile(r"(?:^|[;&|(\s])sleep\s+\d")
_LISTING = re.compile(r"^\s*(?:cd\s+[^;&|]+(?:&&|;)\s*)?(?:ls|find|tree)\b")
_HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\s*\1\s*(?:\n|$)", re.S)
_EXIT_127 = re.compile(r"Command exited with code 127\s*$")


def trace_stats(path: Path) -> TraceStats:
    """assistant 消息缺少耗时字段时直接抛错：算不出就不出数字，不拿 0 充数。"""
    stats = TraceStats()
    pending_calls = 0  # 上一条 assistant 消息里还没等到结果的工具调用
    # 此刻在跑的是什么：模型请求、工具，或者都不是（重试退避的 sleep 里、被打断的命令已补发结束事件之后）。
    # 整题超时时，超时时刻减前一个事件时刻的那段时间按它记账。
    in_flight: str | None = "model"
    last_ts: float | None = None
    first_ts: float | None = None
    turns = 0
    opening_end: float | None = None
    pending_bash: dict[str, str] = {}  # tool_call_id → 命令原文，等结束事件算 sleep 的耗时
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        event = json.loads(raw)
        etype = event.get("type")
        if etype == "message_end" and event["message"].get("role") == "assistant":
            ms = event["message"].get("duration_ms")
            if ms is None:
                raise ValueError(f"{path}:{no}: assistant message has no duration_ms")
            stats.model_seconds += ms / 1000
            if ms / 1000 >= LONG_MODEL_SECONDS:
                stats.long_thinking_turns += 1
                stats.long_thinking_seconds += ms / 1000
            stats.output_tokens += (event["message"].get("usage") or {}).get("output", 0)
            calls = [c for c in event["message"].get("content", []) if c.get("type") == "toolCall"]
            pending_calls = len(calls)
            in_flight = "tool" if calls else None
            for call in calls:
                if call.get("name") == "bash":
                    arguments = call.get("arguments") or {}
                    command = arguments.get("command") or ""
                    stats.heredoc_chars += sum(len(body) for _, body in _HEREDOC.findall(command))
                    stats.background_requested += arguments.get("background") is True
                    stats.opening_listings += turns <= 2 and bool(_LISTING.match(command))
                    pending_bash[call.get("id")] = command
        elif etype == "tool_execution_end":
            # 工具不存在、参数校验失败的调用根本没执行，loop 不记耗时（loop.py _run_tool_call），按 0 秒算。
            if event.get("interrupted"):
                # 整题超时打断了它，同一轮后面的调用都没执行；之后到 agent_timeout 只是收尾，不算任何一边。
                pending_calls = 0
                in_flight = None
            else:
                pending_calls -= 1
                in_flight = "tool" if pending_calls > 0 else "model"
            seconds = event.get("duration_ms", 0) / 1000
            _add_tool_call(stats, seconds)
            if _SLEEP.search(pending_bash.pop(event.get("tool_call_id"), "")):
                stats.sleep_waits += 1
                stats.sleep_wait_seconds += seconds
            if event.get("tool_name") == "job":
                stats.job_calls += 1
                if (event.get("result", {}).get("details") or {}).get("action") == "wait":
                    stats.job_waits += 1
                    stats.job_wait_seconds += seconds
            text = result_text(event["result"])
            details = event["result"].get("details") or {}
            stats.backgrounded += details.get("background_pid") is not None
            stats.empty_timeouts += text.strip().startswith("Command timed out after")
            stats.exit_127 += bool(_EXIT_127.search(text))
            if event.get("tool_name") == "edit":
                stats.edit_calls += 1
                stats.edit_errors += bool(event.get("is_error"))
            if event.get("is_error"):
                stats.tool_errors += 1
                # interrupted：整题超时打断了这条命令（loop.py 补发的结束事件），和下面旧轨迹的补记一样算一次命令超时。
                stats.tool_timeouts += bool(event.get("interrupted") or TIMEOUT_RE.search(result_text(event["result"])))
        elif etype == "turn_start":
            in_flight = "model"
            turns += 1
            if turns == OPENING_TURNS + 1:
                opening_end = event.get("ts")
        elif etype == "job_notice":
            stats.job_notices += 1
            stats.job_delivered += len(event.get("delivered", []))
        elif etype == "retry":
            stats.retries += 1
            in_flight = None  # 退避的 sleep
        elif etype == "agent_timeout":
            if last_ts is None:
                raise ValueError(f"{path}:{no}: agent_timeout is the first event")
            seconds = event["ts"] - last_ts
            if in_flight == "tool":
                _add_tool_call(stats, seconds)
                stats.tool_errors += 1
                stats.tool_timeouts += 1
            elif in_flight == "model":
                stats.model_seconds += seconds
        if "ts" in event:
            if first_ts is None and etype == "agent_start":
                first_ts = event["ts"]
            last_ts = event["ts"]
    if first_ts is not None:
        end = opening_end if opening_end is not None else last_ts
        stats.opening_seconds = max((end or first_ts) - first_ts, 0.0)
    return stats


def _add_tool_call(stats: TraceStats, seconds: float) -> None:
    stats.tool_calls += 1
    stats.tool_seconds += seconds
    stats.max_tool_seconds = max(stats.max_tool_seconds, seconds)
    stats.long_tool_calls += seconds > LONG_CALL_SECONDS


def percentile(values: list[float], p: float) -> float | None:
    """最近秩法：排序后取第 ceil(p·n) 个。样本只有几十个，不插值。"""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-int(p * 100) * len(ordered) // 100))  # ceil(p·n)，用整数算避免浮点误差
    return ordered[rank - 1]
