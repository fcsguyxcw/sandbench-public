"""轨迹：把 loop 的事件流写成 JSONL，一行一个事件。

只记录“完成”类事件（message_end、tool_execution_end、turn_end 等），不记 message_start：
完整对话可以按顺序把 message_end 里的消息串起来还原，每一步发给模型的输入 = 该步之前的全部消息 + 系统提示（写在第一行 run_start 里）。
每条 assistant 消息带 usage 和 duration_ms（请求耗时），每条工具结果带 duration_ms（执行耗时）。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, TextIO

_SKIPPED = {"message_start", "tool_execution_start"}

# 读轨迹用。bash 工具超时的固定文案（tools/bash.py，照 pi bash.ts），总在结果末尾。
TIMEOUT_RE = re.compile(r"Command timed out after \S+ seconds\s*$")


def result_text(result: dict[str, Any]) -> str:
    """工具结果里的全部文本块拼起来。"""
    content = result.get("content")
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content or [])


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class TrajectoryWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file: TextIO = path.open("w", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        line = {"ts": time.time(), **_jsonable(record)}
        self._file.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._file.flush()  # 进程被杀也不丢已经发生的步骤

    def __call__(self, event: dict[str, Any]) -> None:
        """作为 loop 的 emit 使用。"""
        if event["type"] in _SKIPPED:
            return
        if event["type"] == "agent_end":
            # agent_end 里是整段新消息，和前面的 message_end 重复，只记条数。
            self.write({"type": "agent_end", "message_count": len(event["messages"])})
            return
        if event["type"] == "turn_end":
            # 同理，消息本体已经在 message_end 里。
            self.write({"type": "turn_end", "stop_reason": event["message"].stop_reason, "tool_results": len(event["tool_results"])})
            return
        self.write(event)

    def close(self) -> None:
        self._file.close()
