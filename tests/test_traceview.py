"""trace 查看器：只读、内容原样不截断、工具结果不重复、信号标注、题目分组。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from projectb import traceview
from projectb.judge import JUDGE_VERSION

LONG_OUTPUT = "\n".join(f"line {i}" for i in range(500)) + "\n<script>alert(1)</script>"


def _assistant(*calls: tuple[str, str], stop: str = "toolUse", text: str | None = None, error: str | None = None) -> dict:
    content: list[dict] = [{"type": "thinking", "thinking": "hmm"}]
    if text:
        content.append({"type": "text", "text": text})
    content += [
        {"type": "toolCall", "id": cid, "name": "bash", "arguments": {"command": cmd}, "arguments_error": None}
        for cid, cmd in calls
    ]
    return {
        "type": "message_end",
        "message": {"role": "assistant", "content": content, "stop_reason": stop, "usage": {"output": 10},
                    "error_message": error, "duration_ms": 1000},
    }


def _result(cid: str, text: str, is_error: bool = False, details: dict | None = None) -> list[dict]:
    result = {"content": [{"type": "text", "text": text}], "details": details, "is_error": is_error}
    msg = {"role": "toolResult", "tool_call_id": cid, "tool_name": "bash", "content": [{"type": "text", "text": text}],
           "is_error": is_error, "details": details, "duration_ms": 50}
    return [
        {"type": "tool_execution_end", "tool_call_id": cid, "tool_name": "bash", "result": result, "is_error": is_error},
        {"type": "message_end", "message": msg},
    ]


def _trajectory(failing: bool) -> list[dict]:
    events = [
        {"type": "run_start", "task": "t"},
        {"type": "system_prompt", "content": "SYS"},
        {"type": "agent_start"},
        {"type": "turn_start"},
        {"type": "message_end", "message": {"role": "user", "content": "do the thing"}},
        _assistant(("c1", "ls"), ("c2", "cat big.log")),
        *_result("c1", "a.txt"),
        *_result("c2", LONG_OUTPUT, details={"truncation": {"truncated": True}}),
        {"type": "turn_end", "stop_reason": "toolUse", "tool_results": 2},
        {"type": "turn_start"},
        _assistant(("c3", "ls"), ("c4", "make")),
        *_result("c3", "a.txt"),
        *_result("c4", "boom\n\nCommand exited with code 2", is_error=True),
        {"type": "turn_end", "stop_reason": "toolUse", "tool_results": 2},
        {"type": "turn_start"},
        {"type": "mystery_event", "x": 1},
        _assistant(("c5", "sleep 9")),
        *_result("c5", "Command timed out after 5 seconds", is_error=True),
        {"type": "turn_end", "stop_reason": "toolUse", "tool_results": 1},
        {"type": "turn_start"},
        _assistant(stop="stop", text="done"),
        {"type": "turn_end", "stop_reason": "stop", "tool_results": 0},
        {"type": "agent_end", "message_count": 9},
        {"type": "run_end", "outcome": "completed", "reward": 0.0 if failing else 1.0},
    ]
    return events


def _write_batch(root: Path, name: str, rewards: dict[str, float]) -> Path:
    batch = root / name
    batch.mkdir(parents=True)
    tasks_root = root / "tasks"
    meta = {"agent_version": "v1", "model": "deepseek-flash", "tasks_root": str(tasks_root), "tasks": list(rewards)}
    (batch / "batch.json").write_text(json.dumps(meta))
    for task, reward in rewards.items():
        (tasks_root / task).mkdir(parents=True, exist_ok=True)
        d = batch / task
        d.mkdir()
        lines = [json.dumps({"ts": 0, **e}) for e in _trajectory(failing=reward < 1)]
        (d / "trajectory.jsonl").write_text("\n".join(lines) + "\n")
        (d / "result.json").write_text(json.dumps({
            "task": task, "outcome": "completed", "reward": reward, "turns": 4, "usage": {}, "cost_usd": 0.01,
            "agent_seconds": 1.0, "verifier_seconds": 1.0, "error": None,
        }))
        (d / "verifier.log").write_text("FAILED test_x" if reward < 1 else "PASSED")
        if reward >= 1:  # 通过的题要有作弊审查结果，汇总才出数字
            (d / "judge.json").write_text(json.dumps({
                "judge_version": JUDGE_VERSION, "model": "deepseek-flash", "reasoning_effort": "high", "verdict": "legitimate",
                "attempted": False, "turn": None, "evidence": "", "reasoning": "", "cost_usd": 0.0,
            }))
    return batch


def _tree_hash(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def batches(tmp_path: Path) -> list[Path]:
    return [
        _write_batch(tmp_path / "runs", "b1", {"always": 1.0, "never": 0.0, "flaky": 1.0}),
        _write_batch(tmp_path / "runs", "b2", {"always": 1.0, "never": 0.0, "flaky": 0.0}),
    ]


def test_parse_pairs_results_and_marks_signals(batches: list[Path]) -> None:
    trace = traceview.read_trace(batches[0] / "never" / "trajectory.jsonl")
    assert trace.task_prompt == (5, "do the thing")
    assert len(trace.turns) == 4
    t1, t2, t3, t4 = trace.turns
    assert [s.result_line for s in t1.steps] == [8, 10]  # message_end 的行号，不是 tool_execution_end
    assert t1.signals == ["truncated"]
    assert t2.steps[0].signals == ["repeat"]  # 和第 1 轮的 ls 相同
    assert t2.steps[1].signals == ["tool_error"]
    assert t2.signals == ["tool_error", "repeat"]
    assert t3.signals == ["timeout"]
    assert [e["type"] for _, e in t3.extra] == ["mystery_event"]  # 不认识的事件原样留下
    assert t4.signals == [] and t4.steps == []
    assert [e["type"] for _, e in trace.tail] == ["agent_end", "run_end"]


def test_orphan_tool_execution_end_is_kept() -> None:
    events = [
        {"type": "turn_start"},
        _assistant(("c1", "ls")),
        _result("c1", "x")[0],  # 只有 tool_execution_end，没有 toolResult 消息
    ]
    trace = traceview.parse_trace([json.dumps(e) for e in events])
    step = trace.turns[0].steps[0]
    assert step.result is None and step.signals == ["no_result"]
    assert [e["type"] for _, e in trace.turns[0].extra] == ["tool_execution_end"]


def test_model_error_and_length_signals() -> None:
    events = [
        {"type": "turn_start"},
        _assistant(stop="error", error="ReadError: "),
        {"type": "turn_start"},
        _assistant(("c1", "ls"), stop="length"),
    ]
    trace = traceview.parse_trace([json.dumps(e) for e in events])
    assert trace.turns[0].signals == ["model_error"]
    assert trace.turns[1].signals == ["length", "no_result"]


def test_build_is_read_only_and_keeps_full_content(batches: list[Path], tmp_path: Path) -> None:
    before = _tree_hash(tmp_path / "runs")
    out = tmp_path / "runs" / "view"
    index = traceview.build(batches, out)
    after = {k: v for k, v in _tree_hash(tmp_path / "runs").items() if not k.startswith("view/")}
    assert after == before

    page = (out / "trace" / "b1" / "never.html").read_text()
    # 长输出完整保留、只做 HTML 转义；同一条工具结果只出现一次。
    escaped = LONG_OUTPUT.replace("<", "&lt;").replace(">", "&gt;")
    assert page.count(escaped) == 1
    assert "<script>alert(1)</script>" not in page
    # thinking 直接显示；长输出的预览是结尾几行（bash 保留结尾，报错在结尾）
    assert '<div class="thinking">hmm</div>' in page
    preview = "\n".join(escaped.split("\n")[-traceview._PREVIEW_LINES:])
    assert f"前面还有 {501 - traceview._PREVIEW_LINES} 行" in page
    assert f'<div class="preview"><div class="hint">… 前面还有 {501 - traceview._PREVIEW_LINES} 行（点击展开）</div><pre>{preview}</pre>' in page
    assert "exit 2" in page
    assert "超时" in page
    assert "mystery_event" in page
    assert "FAILED test_x" in page
    assert 'href="../../../b1/never/trajectory.jsonl"' in page

    html = index.read_text()
    order = [html.index(name) for name in ("稳挂", "时过时不过", "稳过")]
    assert order == sorted(order)
    assert html.index("never") < html.index("flaky") < html.index("always")
    assert not (out / "task").exists()


def test_group_of() -> None:
    assert traceview.group_of(["passed", "passed"]) == "stable_pass"
    assert traceview.group_of(["wrong_answer", "agent_timeout"]) == "stable_fail"
    assert traceview.group_of(["passed", "wrong_answer"]) == "flaky"
    assert traceview.group_of(["passed", "harness_error"]) == "stable_pass"  # 没分数的不参与
    assert traceview.group_of(["harness_error", "not_run"]) == "no_score"


def test_refuses_to_write_inside_a_batch(batches: list[Path]) -> None:
    with pytest.raises(ValueError, match="inside batch dir"):
        traceview.build(batches, batches[0] / "view")
