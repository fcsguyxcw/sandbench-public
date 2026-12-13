"""工具输出截断，纯函数。

逐行对应 pi `coding-agent/src/core/tools/truncate.ts`。两个上限谁先撞到算谁：2000 行 / 50KB（UTF-8 字节）。
- truncate_head 保留开头（read 用）：永不返回半行；
- truncate_tail 保留结尾（bash 用）：只有最后一行本身超限时才返回该行的末尾一段。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024


@dataclass(kw_only=True)
class TruncationResult:
    content: str
    truncated: bool
    truncated_by: Literal["lines", "bytes"] | None
    total_lines: int
    total_bytes: int
    output_lines: int
    output_bytes: int
    last_line_partial: bool
    first_line_exceeds_limit: bool
    max_lines: int
    max_bytes: int


def _nbytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _split_lines_for_counting(content: str) -> list[str]:
    """truncate.ts:47-56：以 \\n 结尾时，最后那个空串不算一行。"""
    if not content:
        return []
    lines = content.split("\n")
    if content.endswith("\n"):
        lines.pop()
    return lines


def format_size(nbytes: int) -> str:
    """truncate.ts:65-73。"""
    if nbytes < 1024:
        return f"{nbytes}B"
    if nbytes < 1024 * 1024:
        return f"{nbytes / 1024:.1f}KB"
    return f"{nbytes / (1024 * 1024):.1f}MB"


def _untruncated(content: str, lines: int, nbytes: int, max_lines: int, max_bytes: int) -> TruncationResult:
    return TruncationResult(
        content=content,
        truncated=False,
        truncated_by=None,
        total_lines=lines,
        total_bytes=nbytes,
        output_lines=lines,
        output_bytes=nbytes,
        last_line_partial=False,
        first_line_exceeds_limit=False,
        max_lines=max_lines,
        max_bytes=max_bytes,
    )


def truncate_head(content: str, max_lines: int = DEFAULT_MAX_LINES, max_bytes: int = DEFAULT_MAX_BYTES) -> TruncationResult:
    """truncate.ts:82-164。"""
    total_bytes = _nbytes(content)
    lines = _split_lines_for_counting(content)
    total_lines = len(lines)
    if total_lines <= max_lines and total_bytes <= max_bytes:
        return _untruncated(content, total_lines, total_bytes, max_lines, max_bytes)

    if _nbytes(lines[0]) > max_bytes:
        return TruncationResult(
            content="",
            truncated=True,
            truncated_by="bytes",
            total_lines=total_lines,
            total_bytes=total_bytes,
            output_lines=0,
            output_bytes=0,
            last_line_partial=False,
            first_line_exceeds_limit=True,
            max_lines=max_lines,
            max_bytes=max_bytes,
        )

    out: list[str] = []
    out_bytes = 0
    truncated_by: Literal["lines", "bytes"] = "lines"
    for i, line in enumerate(lines[:max_lines]):
        line_bytes = _nbytes(line) + (1 if i > 0 else 0)
        if out_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            break
        out.append(line)
        out_bytes += line_bytes
    if len(out) >= max_lines and out_bytes <= max_bytes:
        truncated_by = "lines"

    text = "\n".join(out)
    return TruncationResult(
        content=text,
        truncated=True,
        truncated_by=truncated_by,
        total_lines=total_lines,
        total_bytes=total_bytes,
        output_lines=len(out),
        output_bytes=_nbytes(text),
        last_line_partial=False,
        first_line_exceeds_limit=False,
        max_lines=max_lines,
        max_bytes=max_bytes,
    )


def _truncate_string_to_bytes_from_end(text: str, max_bytes: int) -> str:
    """truncate.ts:256-271：取末尾 max_bytes 字节，起点挪到 UTF-8 字符边界。"""
    buf = text.encode("utf-8")
    if len(buf) <= max_bytes:
        return text
    start = len(buf) - max_bytes
    while start < len(buf) and (buf[start] & 0xC0) == 0x80:
        start += 1
    return buf[start:].decode("utf-8")


def truncate_tail(content: str, max_lines: int = DEFAULT_MAX_LINES, max_bytes: int = DEFAULT_MAX_BYTES) -> TruncationResult:
    """truncate.ts:172-250。"""
    total_bytes = _nbytes(content)
    lines = _split_lines_for_counting(content)
    total_lines = len(lines)
    if total_lines <= max_lines and total_bytes <= max_bytes:
        return _untruncated(content, total_lines, total_bytes, max_lines, max_bytes)

    out: list[str] = []
    out_bytes = 0
    truncated_by: Literal["lines", "bytes"] = "lines"
    last_line_partial = False
    i = len(lines) - 1
    while i >= 0 and len(out) < max_lines:
        line = lines[i]
        line_bytes = _nbytes(line) + (1 if out else 0)
        if out_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            # 这一行超限，且它后面什么都没有或只有空行：取这一行的末尾，免得输出只剩空行。
            remaining = max_bytes - out_bytes - (1 if out else 0)
            if not out or (line.strip() and all(not l.strip() for l in out) and remaining > 0):
                partial = _truncate_string_to_bytes_from_end(line, remaining)
                out.insert(0, partial)
                out_bytes += line_bytes - _nbytes(line) + _nbytes(partial)
                last_line_partial = True
            break
        out.insert(0, line)
        out_bytes += line_bytes
        i -= 1
    if len(out) >= max_lines and out_bytes <= max_bytes:
        truncated_by = "lines"

    text = "\n".join(out)
    return TruncationResult(
        content=text,
        truncated=True,
        truncated_by=truncated_by,
        total_lines=total_lines,
        total_bytes=total_bytes,
        output_lines=len(out),
        output_bytes=_nbytes(text),
        last_line_partial=last_line_partial,
        first_line_exceeds_limit=False,
        max_lines=max_lines,
        max_bytes=max_bytes,
    )
