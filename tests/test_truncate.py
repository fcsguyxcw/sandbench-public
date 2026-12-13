"""截断规则：2000 行 / 50KB 谁先到算谁；read 保留开头，bash 保留结尾。"""

from __future__ import annotations

from projectb.tools.truncate import DEFAULT_MAX_BYTES, format_size, truncate_head, truncate_tail


def lines(n: int, width: int = 1) -> str:
    return "\n".join(str(i).zfill(width) for i in range(1, n + 1))


def test_no_truncation_under_both_limits() -> None:
    r = truncate_tail("a\nb\n")
    assert not r.truncated and r.content == "a\nb\n" and r.total_lines == 2


def test_trailing_newline_is_not_an_extra_line() -> None:
    assert truncate_tail("a\n").total_lines == 1
    assert truncate_tail("").total_lines == 0


def test_tail_keeps_last_lines_when_line_limit_hit() -> None:
    r = truncate_tail(lines(2500, 4))
    assert r.truncated and r.truncated_by == "lines"
    assert r.output_lines == 2000
    assert r.content.splitlines()[0] == "0501" and r.content.splitlines()[-1] == "2500"


def test_head_keeps_first_lines_when_line_limit_hit() -> None:
    r = truncate_head(lines(2500, 4))
    assert r.truncated_by == "lines"
    assert r.content.splitlines()[0] == "0001" and r.content.splitlines()[-1] == "2000"


def test_byte_limit_wins_when_hit_first() -> None:
    content = "\n".join("x" * 99 for _ in range(1000))  # 1000 行 × 100 字节 ≈ 100KB
    r = truncate_tail(content)
    assert r.truncated_by == "bytes"
    assert r.output_bytes <= DEFAULT_MAX_BYTES
    assert r.output_lines == 512  # 512 * 100 - 1 = 51199 字节
    assert not r.last_line_partial


def test_head_never_returns_partial_line_and_flags_huge_first_line() -> None:
    r = truncate_head("y" * (DEFAULT_MAX_BYTES + 1) + "\nshort")
    assert r.content == "" and r.first_line_exceeds_limit


def test_tail_takes_end_of_huge_last_line() -> None:
    r = truncate_tail("start\n" + "a" * 10 + "z" * DEFAULT_MAX_BYTES)
    assert r.last_line_partial
    assert r.content == "z" * DEFAULT_MAX_BYTES


def test_tail_partial_line_when_only_blank_lines_follow() -> None:
    r = truncate_tail("z" * (DEFAULT_MAX_BYTES + 10) + "\n\n")
    assert r.last_line_partial
    assert r.content.endswith("\n") and r.content.strip("\n") == "z" * (DEFAULT_MAX_BYTES - 1)


def test_tail_partial_line_cuts_at_utf8_boundary() -> None:
    r = truncate_tail("中" * 20000)  # 每个 3 字节，共 60000 字节
    assert r.last_line_partial
    assert r.content == "中" * (DEFAULT_MAX_BYTES // 3)
    r.content.encode("utf-8")  # 不是半个字符


def test_format_size() -> None:
    assert format_size(512) == "512B"
    assert format_size(DEFAULT_MAX_BYTES) == "50.0KB"
    assert format_size(3 * 1024 * 1024) == "3.0MB"
