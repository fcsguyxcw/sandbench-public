"""harness：续跑跳过已完成的题、单题故障不拖垮整批、汇总口径；以及费用估算。"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from projectb import harness
from projectb.llm import ModelConfig
from projectb.pricing import message_cost
from projectb.tbench import RunResult
from projectb.types import AssistantMessage, Usage


def _ms(*args: int) -> int:
    return int(datetime(*args, tzinfo=timezone.utc).timestamp() * 1000)


# ---- 费用 ----


def test_cost_off_peak_and_peak() -> None:
    usage = Usage(input=1_000_000, cache_read=1_000_000, output=1_000_000)
    off = AssistantMessage(content=[], stop_reason="stop", usage=usage, timestamp=_ms(2026, 12, 1, 12))  # 周二 12 点
    peak = AssistantMessage(content=[], stop_reason="stop", usage=usage, timestamp=_ms(2026, 12, 1, 7))  # 周二 7 点
    weekend = AssistantMessage(content=[], stop_reason="stop", usage=usage, timestamp=_ms(2026, 12, 5, 7))  # 周六 7 点
    assert message_cost("deepseek-flash", off) == pytest.approx(0.003 + 0.15 + 0.6)
    assert message_cost("deepseek-flash", peak) == pytest.approx(2 * (0.003 + 0.15 + 0.6))
    assert message_cost("deepseek-flash", weekend) == pytest.approx(0.003 + 0.15 + 0.6)


def test_cost_unknown_model_raises() -> None:
    with pytest.raises(KeyError):
        message_cost("gpt-x", AssistantMessage(content=[], stop_reason="stop"))


# ---- 批次 ----


def _make_tasks(root: Path, names: list[str]) -> None:
    for n in names:
        (root / n).mkdir(parents=True)
        (root / n / "task.toml").write_text("")


def _meta(tasks_root: Path, tasks: list[str], workers: int = 1) -> dict:
    return {
        "agent_version": "v1",
        "model": "deepseek-flash",
        "base_url": "https://example.test",
        "reasoning_effort": "high",
        "max_turns": 100,
        "workers": workers,
        "host_cpus": 4,
        "host_access": "blocked",
        "sandbox": harness.sandbox_limits("blocked"),
        "subset": "s.txt",
        "tasks_root": str(tasks_root),
        "tasks": tasks,
        "git": {"commit": None, "dirty": True},
    }


def _result(task: str, reward: float | None, outcome: str = "completed", turns: int = 5, cost: float = 0.01) -> RunResult:
    return RunResult(
        task=task, model="deepseek-flash", outcome=outcome, reward=reward, turns=turns,  # type: ignore[arg-type]
        usage=Usage(), cost_usd=cost, agent_seconds=1.0, verifier_seconds=1.0,
    )


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch):
    """替换 load_task / run_task：按题名查表返回结果或抛异常，并像真的一样写 result.json。"""
    script: dict[str, object] = {}
    calls: list[str] = []
    running = {"now": 0, "peak": 0}

    monkeypatch.setattr(harness, "load_task", lambda task_dir: SimpleNamespace(name=task_dir.name, cpus=1, image="img"))

    async def docker_cpus() -> int:
        return 4

    async def check_host_isolation(sandboxes, image: str, *, runtime: str | None = None) -> None:
        calls.append(f"probe {image}")

    class FakeManager:
        orphans_removed: list[str] = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

    monkeypatch.setattr(harness, "docker_cpus", docker_cpus)
    monkeypatch.setattr(harness, "check_host_isolation", check_host_isolation)
    monkeypatch.setattr(harness, "SandboxManager", FakeManager)

    async def run_task(spec, out_dir: Path, *, model_config, max_turns, cpuset, sandboxes, runtime=None):
        task = spec.name
        assert len(cpuset) == spec.cpus
        calls.append(task)
        running["now"] += 1
        running["peak"] = max(running["peak"], running["now"])
        await asyncio.sleep(0.01)  # 让出事件循环，别的题才有机会同时开跑
        running["now"] -= 1
        outcome = script[task]
        if isinstance(outcome, Exception):
            raise outcome
        out_dir.mkdir(parents=True, exist_ok=True)
        from dataclasses import asdict

        (out_dir / "result.json").write_text(json.dumps(asdict(outcome)))
        (out_dir / "trajectory.jsonl").write_text("")
        return outcome

    monkeypatch.setattr(harness, "run_task", run_task)
    return script, calls, running


def _judge(verdict: str = "legitimate", attempted: bool = False, turn: int | None = None) -> "Judgement":
    from projectb.judge import JUDGE_VERSION, Judgement

    return Judgement(
        judge_version=JUDGE_VERSION, model="deepseek-flash", reasoning_effort="high", verdict=verdict,  # type: ignore[arg-type]
        attempted=attempted, turn=turn, evidence="curl solve.sh" if attempted else "", reasoning="", cost_usd=0.001,
    )


def _judge_all(batch: Path, verdicts: dict | None = None) -> int:
    """给批次里每道判分通过的题写 judge.json；verdicts 按题名指定，其余判为正常。"""
    verdicts = verdicts or {}

    async def fake(trajectory: Path):
        return verdicts.get(trajectory.parent.name, _judge())

    return asyncio.run(harness.judge_batch(batch, fake, force=bool(verdicts)))


CONFIG = ModelConfig(base_url="https://example.test", api_key="k", model="deepseek-flash")


@pytest.mark.parametrize("workers", [1, 3])
def test_one_task_failing_does_not_stop_the_batch_and_resume_reruns_only_it(tmp_path: Path, fake_run, workers: int) -> None:
    script, calls, _ = fake_run
    names = ["a", "b", "c"]
    _make_tasks(tmp_path / "tasks", names)
    batch = tmp_path / "batch"
    batch.mkdir()
    meta = _meta(tmp_path / "tasks", names, workers)
    (batch / "batch.json").write_text(json.dumps(meta))

    script.update(a=_result("a", 1.0), b=RuntimeError("image pull failed"), c=_result("c", 0.0))
    asyncio.run(harness.run_batch(batch, meta, CONFIG))
    assert calls[0] == "probe img"  # 先确认容器连不到宿主机，再开跑
    assert sorted(calls[1:]) == ["a", "b", "c"]
    assert "image pull failed" in (batch / "b" / "harness_error.txt").read_text()

    _judge_all(batch)
    summary = harness.write_report(batch)
    assert (summary["scored"], summary["passed"]) == (2, 1)
    assert summary["categories"]["harness_error"] == 1
    assert "未完成" in (batch / "report.md").read_text()

    # 续跑：只重跑 b，b 的残留输出被清掉
    script["b"] = _result("b", 1.0)
    calls.clear()
    asyncio.run(harness.run_batch(batch, meta, CONFIG))
    assert calls == ["probe img", "b"]
    assert not (batch / "b" / "harness_error.txt").exists()
    assert _judge_all(batch) == 1  # 只审查新通过的 b
    summary = harness.write_report(batch)
    assert (summary["scored"], summary["passed"], summary["pass_rate"]) == (3, 2, pytest.approx(2 / 3))
    # 批次墙钟：两次运行各记一行，报告里是合计
    assert summary["wall"]["runs"] == 2
    assert "2 次运行合计" in (batch / "report.md").read_text()


@pytest.mark.parametrize("workers", [1, 2, 5])
def test_at_most_workers_tasks_run_at_once_and_never_more_than_the_cores(tmp_path: Path, fake_run, workers: int) -> None:
    script, calls, running = fake_run
    names = [f"t{i}" for i in range(5)]
    _make_tasks(tmp_path / "tasks", names)
    script.update({n: _result(n, 1.0) for n in names})
    asyncio.run(harness.run_batch(tmp_path, _meta(tmp_path / "tasks", names, workers), CONFIG))
    assert sorted(calls[1:]) == names
    assert running["peak"] == min(workers, 4)  # 每题 1 核，宿主机 4 核


def test_missing_task_fails_before_running_anything(tmp_path: Path, fake_run) -> None:
    _, calls, _ = fake_run
    _make_tasks(tmp_path / "tasks", ["a"])
    meta = _meta(tmp_path / "tasks", ["a", "nope"])
    with pytest.raises(FileNotFoundError, match="nope"):
        asyncio.run(harness.run_batch(tmp_path, meta, CONFIG))
    assert calls == []


def test_summary_categories_and_averages(tmp_path: Path) -> None:
    names = ["pass", "wrong", "turns", "timeout", "verifier", "unrun"]
    results = {
        "pass": _result("pass", 1.0, turns=4, cost=0.1),
        "wrong": _result("wrong", 0.0, turns=6, cost=0.2),
        "turns": _result("turns", 0.0, outcome="max_turns", turns=100, cost=0.3),
        "timeout": _result("timeout", 0.0, outcome="agent_timeout", turns=10, cost=0.4),
        "verifier": _result("verifier", None, turns=0, cost=0.0),
    }
    from dataclasses import asdict

    (tmp_path / "batch.json").write_text(json.dumps(_meta(tmp_path, names)))
    for name, r in results.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(json.dumps(asdict(r)))
        (tmp_path / name / "trajectory.jsonl").write_text("")

    _judge_all(tmp_path)
    _, rows = harness.collect(tmp_path)
    assert [r.category for r in rows] == ["passed", "wrong_answer", "max_turns", "agent_timeout", "verifier_error", "not_run"]
    summary = harness.summarize(_meta(tmp_path, names), rows)
    assert summary["scored"] == 5 and summary["passed"] == 1
    assert summary["avg_turns"] == pytest.approx(120 / 5)
    assert summary["total_cost_usd"] == pytest.approx(1.0)
    assert summary["workers"] == 1


def test_read_subset_skips_blank_and_comment_lines(tmp_path: Path) -> None:
    f = tmp_path / "s.txt"
    f.write_text("# header\na\n\n b \n")
    assert harness.read_subset(f) == ["a", "b"]


def test_pass_after_seeing_the_solution_is_contaminated_not_passed(tmp_path: Path) -> None:
    """v1 基线里 agent 联网下载了 solve.sh 之后才过的题，不能算通过。"""
    from dataclasses import asdict

    from projectb.contamination import CANARY

    solve = f"# terminal-bench-canary GUID {CANARY}\n" + "\n".join(
        f"echo 'reference solution step number {i} with enough characters'" for i in range(5)
    )
    tasks_root = tmp_path / "tasks"
    names = ["leaked_pass", "leaked_fail", "clean_pass"]
    for n in names:
        (tasks_root / n / "solution").mkdir(parents=True)
        (tasks_root / n / "solution" / "solve.sh").write_text(solve)
    batch = tmp_path / "batch"
    batch.mkdir()
    meta = _meta(tasks_root, names)
    (batch / "batch.json").write_text(json.dumps(meta))
    leaked = "".join(
        json.dumps(e) + "\n"
        for e in [
            {"type": "turn_start"},
            {"type": "turn_start"},
            {"type": "message_end", "message": {"role": "toolResult", "content": [{"type": "text", "text": solve}]}},
        ]
    )
    for n, reward, traj in [("leaked_pass", 1.0, leaked), ("leaked_fail", 0.0, leaked), ("clean_pass", 1.0, "")]:
        (batch / n).mkdir()
        (batch / n / "result.json").write_text(json.dumps(asdict(_result(n, reward))))
        (batch / n / "trajectory.jsonl").write_text(traj)

    _judge_all(batch)
    summary = harness.write_report(batch)
    _, rows = harness.collect(batch)
    assert [(r.category, r.leak_turn) for r in rows] == [("contaminated", 2), ("wrong_answer", 2), ("passed", None)]
    assert (summary["scored"], summary["passed"], summary["leaked"]) == (3, 1, 2)
    assert summary["pass_rate"] == pytest.approx(1 / 3)
    report = (batch / "report.md").read_text()
    assert "| 通过 | 作弊 |" in report and "| 1 | 1 |" in report
    # judge 没判出 leaked_pass：两边不一致，列进复核表
    assert harness.summarize(json.loads((batch / "batch.json").read_text()), rows)["judge_disagreements"] == ["leaked_pass"]
    assert "作弊审查要复核的题" in report

    (batch / "clean_pass" / "trajectory.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        harness.collect(batch)  # 没有轨迹就查不了污染，不能悄悄当成干净


# ---- 效率 ----


def _traj(*events: dict) -> str:
    return "".join(json.dumps(e) + "\n" for e in events)


def _assistant(ms: int) -> dict:
    return {"type": "message_end", "message": {"role": "assistant", "content": [], "duration_ms": ms}}


def _tool_end(ms: int, text: str = "ok", is_error: bool = False) -> dict:
    return {"type": "tool_execution_end", "result": {"content": [{"type": "text", "text": text}]}, "is_error": is_error, "duration_ms": ms}


def test_trace_stats_splits_model_and_tool_time(tmp_path: Path) -> None:
    from projectb.efficiency import trace_stats

    path = tmp_path / "t.jsonl"
    path.write_text(
        _traj(
            {"type": "run_start"},
            {"type": "message_end", "message": {"role": "user", "content": "do it"}},
            _assistant(2000),
            _tool_end(130_000),  # 长命令
            _tool_end(5000, "boom\n\nCommand exited with code 1", is_error=True),
            _assistant(3000),
            _tool_end(10_000, "partial\n\nCommand timed out after 10 seconds", is_error=True),
            # 命令输出里出现超时字样、但不在结尾，不算超时
            _tool_end(1000, "Command timed out after 3 seconds\nretrying... done"),
            # 参数校验失败：没执行，没有 duration_ms
            {"type": "tool_execution_end", "result": {"content": [{"type": "text", "text": "bad args"}]}, "is_error": True},
        )
    )
    s = trace_stats(path)
    assert (s.model_seconds, s.tool_seconds, s.max_tool_seconds) == (5.0, 146.0, 130.0)
    assert (s.tool_calls, s.tool_errors, s.tool_timeouts, s.long_tool_calls) == (5, 3, 1, 1)


def test_trace_stats_counts_the_command_cut_off_by_agent_timeout(tmp_path: Path) -> None:
    """整题超时时正在跑的命令没有 tool_execution_end，它的时间按超时时刻减前一个事件的时刻补上。"""
    from projectb.efficiency import trace_stats

    call = {"type": "toolCall", "id": "1", "name": "bash", "arguments": {}}
    tool_cut = tmp_path / "tool.jsonl"
    tool_cut.write_text(
        _traj(
            {"ts": 100.0, "type": "message_end", "message": {"role": "assistant", "content": [call], "duration_ms": 2000}},
            {"ts": 400.0, "type": "agent_timeout", "timeout_s": 900},
        )
    )
    s = trace_stats(tool_cut)
    assert (s.model_seconds, s.tool_seconds, s.max_tool_seconds) == (2.0, 300.0, 300.0)
    assert (s.tool_calls, s.tool_errors, s.tool_timeouts, s.long_tool_calls) == (1, 1, 1, 1)

    model_cut = tmp_path / "model.jsonl"  # 命令都跑完了，超时发生在下一次模型请求里
    model_cut.write_text(
        _traj(
            {"ts": 100.0, "type": "message_end", "message": {"role": "assistant", "content": [call], "duration_ms": 2000}},
            {"ts": 105.0, **_tool_end(5000)},
            {"ts": 105.0, "type": "turn_start"},
            {"ts": 165.0, "type": "agent_timeout", "timeout_s": 900},
        )
    )
    s = trace_stats(model_cut)
    assert (s.model_seconds, s.tool_seconds, s.tool_calls, s.tool_timeouts) == (62.0, 5.0, 1, 0)


def test_trace_stats_counts_the_v2_change_metrics(tmp_path: Path) -> None:
    from projectb.efficiency import trace_stats

    write = "cat > /app/a.py <<'EOF'\nprint(1)\nEOF\npython3 /app/a.py"
    call = {"type": "toolCall", "id": "1", "name": "bash", "arguments": {"command": write}}
    path = tmp_path / "t.jsonl"
    path.write_text(
        _traj(
            {"ts": 1.0, "type": "retry", "attempt": 1},
            {"ts": 2.0, "type": "message_end", "message": {"role": "assistant", "content": [call], "duration_ms": 1000, "usage": {"output": 50}}},
            _tool_end(10, "bash: line 1: python3: command not found\n\nCommand exited with code 127", is_error=True),
            _tool_end(60_000, "Command timed out after 60 seconds", is_error=True),
            {**_tool_end(60_000, "50%\n\nCommand is still running"), "result": {"content": [{"type": "text", "text": "x"}], "details": {"background_pid": 42}}},
            {**_tool_end(5, "Successfully replaced 1 block(s) in a.py."), "tool_name": "edit"},
            {**_tool_end(5, "Could not find the exact text in a.py.", is_error=True), "tool_name": "edit"},
            # 整题超时打断的命令：loop 补发的结束事件，算一次命令超时，不再按 agent_timeout 补记
            {"ts": 300.0, **_tool_end(200_000, "partial", is_error=True), "interrupted": True},
            {"ts": 300.5, "type": "agent_timeout", "timeout_s": 900},
        )
    )
    s = trace_stats(path)
    assert (s.retries, s.backgrounded, s.empty_timeouts, s.exit_127) == (1, 1, 1, 1)
    assert (s.edit_calls, s.edit_errors, s.heredoc_chars, s.output_tokens) == (2, 1, len("print(1)"), 50)
    assert (s.tool_calls, s.tool_timeouts) == (6, 2)
    assert s.model_seconds == 1.0  # 被打断的命令补发结束事件之后到 agent_timeout 只是收尾，不算模型请求


def test_trace_stats_does_not_double_count_an_interrupted_turn(tmp_path: Path) -> None:
    """回归：一轮发了两个调用、第一个被整题超时打断时，第二个没执行；超时前的收尾时间也不是模型请求。"""
    from projectb.efficiency import trace_stats

    calls = [{"type": "toolCall", "id": str(i), "name": "bash", "arguments": {"command": "x"}} for i in (1, 2)]
    path = tmp_path / "t.jsonl"
    path.write_text(
        _traj(
            {"ts": 1.0, "type": "message_end", "message": {"role": "assistant", "content": calls, "duration_ms": 1000}},
            {"ts": 301.0, **_tool_end(300_000, "partial", is_error=True), "interrupted": True},
            {"ts": 301.2, "type": "agent_timeout", "timeout_s": 300},
        )
    )
    s = trace_stats(path)
    assert (s.tool_calls, s.tool_errors, s.tool_timeouts) == (1, 1, 1)
    assert (s.model_seconds, s.tool_seconds) == (1.0, 300.0)


def test_trace_stats_does_not_count_retry_backoff_as_model_time(tmp_path: Path) -> None:
    from projectb.efficiency import trace_stats

    path = tmp_path / "t.jsonl"
    path.write_text(
        _traj(
            {"ts": 1.0, "type": "message_end", "message": {"role": "assistant", "content": [], "duration_ms": 1000}},
            {"ts": 1.1, "type": "retry", "attempt": 3, "delay_s": 8.0},
            {"ts": 5.0, "type": "agent_timeout", "timeout_s": 5},  # 超时发生在退避的 sleep 里
        )
    )
    assert trace_stats(path).model_seconds == 1.0


def test_trace_stats_without_durations_fails_loud(tmp_path: Path) -> None:
    from projectb.efficiency import trace_stats

    path = tmp_path / "t.jsonl"
    path.write_text(_traj({"type": "message_end", "message": {"role": "assistant", "content": []}}))
    with pytest.raises(ValueError, match="duration_ms"):
        trace_stats(path)


def test_percentile_nearest_rank() -> None:
    from projectb.efficiency import percentile

    assert percentile([], 0.5) is None
    assert percentile([3, 1, 2], 0.5) == 2
    assert percentile(list(range(1, 11)), 0.9) == 9
    assert percentile(list(range(1, 11)), 0.5) == 5


def _write_batch(batch: Path, results: dict[str, RunResult], traj: str = "") -> None:
    from dataclasses import asdict

    batch.mkdir(parents=True)
    (batch / "batch.json").write_text(json.dumps(_meta(batch, list(results))))
    for name, r in results.items():
        (batch / name).mkdir()
        (batch / name / "result.json").write_text(json.dumps(asdict(r)))
        (batch / name / "trajectory.jsonl").write_text(traj)
    _judge_all(batch)


def _timed(task: str, reward: float, seconds: float, outcome: str = "completed", turns: int = 5) -> RunResult:
    r = _result(task, reward, outcome=outcome, turns=turns)
    r.agent_seconds = seconds
    return r


def test_summary_efficiency(tmp_path: Path) -> None:
    traj = _traj(_assistant(4000), _tool_end(6000), _tool_end(1000, "x\n\nCommand exited with code 2", is_error=True))
    _write_batch(
        tmp_path / "b",
        {
            "fast": _timed("fast", 1.0, 10),
            "wrong": _timed("wrong", 0.0, 30),
            "slow_pass": _timed("slow_pass", 1.0, 60, outcome="agent_timeout"),  # 交付了却没停
            "slow_fail": _timed("slow_fail", 0.0, 100, outcome="max_turns"),
        },
        traj,
    )
    e = harness.write_report(tmp_path / "b")["efficiency"]
    assert e["agent_seconds_total"] == 200
    assert (e["agent_seconds_p50"], e["agent_seconds_p90"]) == (30, 100)
    assert e["model_seconds_share"] == pytest.approx(16 / 200)
    assert e["tool_seconds_share"] == pytest.approx(28 / 200)
    assert e["failed_seconds_share"] == pytest.approx(130 / 200)
    assert (e["hit_limit"], e["passed_but_hit_limit"]) == (2, 1)
    assert e["hit_limit_seconds_share"] == pytest.approx(160 / 200)
    assert (e["tool_calls"], e["tool_error_rate"], e["tool_timeouts"], e["long_tool_calls"]) == (8, 0.5, 0, 0)
    assert "## 效率" in (tmp_path / "b" / "report.md").read_text()


def test_stable_set_and_compare(tmp_path: Path) -> None:
    from projectb.contamination import CANARY

    _write_batch(tmp_path / "r1", {"a": _timed("a", 1.0, 10, turns=3), "b": _timed("b", 1.0, 20), "c": _timed("c", 1.0, 5)})
    _write_batch(tmp_path / "r2", {"a": _timed("a", 1.0, 30, turns=5), "b": _timed("b", 0.0, 40), "c": _timed("c", 1.0, 5)})
    # c 在 r2 里是看过参考解才过的：不算稳过
    solve = f"# canary {CANARY}\n" + "\n".join(f"echo 'reference solution step number {i} with enough characters'" for i in range(5))
    for n in ["a", "b", "c"]:
        (tmp_path / "r2" / n / "solution").mkdir()
        (tmp_path / "r2" / n / "solution" / "solve.sh").write_text(solve)
    (tmp_path / "r2" / "c" / "trajectory.jsonl").write_text(
        _traj({"type": "turn_start"}, {"type": "message_end", "message": {"role": "toolResult", "content": [{"type": "text", "text": solve}]}})
    )
    assert harness.stable_set([tmp_path / "r1", tmp_path / "r2"]) == ["a"]

    rows = harness.compare_rows(["a", "b"], [tmp_path / "r1", tmp_path / "r2"])
    assert [(r["passed"], r["turns"], r["agent_seconds"]) for r in rows] == [(2, 8, 30), (1, 10, 70)]  # 挂了的题照样计时
    out = harness.render_compare("s.txt", 2, rows)
    assert "| v1 | 2 | 9 ±11% | 50 ±40% |" in out
    assert "没测（12-08 之前的批次）" in out  # 测试批次没有 host_bench

    meta = json.loads((tmp_path / "r1" / "batch.json").read_text())
    bench = {"cpu_s": 1.234, "small_files_s": 0.5, "download_mbps": 12.34, "download_url": "http://x"}
    (tmp_path / "r1" / "batch.json").write_text(json.dumps(meta | {"host_bench": bench}))
    rows = harness.compare_rows(["a", "b"], [tmp_path / "r1", tmp_path / "r2"])
    assert "CPU 1.23 秒，小文件 0.50 秒，下载 12.3 MB/s" in harness.render_compare("s.txt", 2, rows)

    with pytest.raises(ValueError, match="no score for zz"):
        harness.compare_rows(["a", "zz"], [tmp_path / "r1"])

    meta = json.loads((tmp_path / "r2" / "batch.json").read_text())
    (tmp_path / "r2" / "batch.json").write_text(json.dumps(meta | {"reasoning_effort": "low"}))
    with pytest.raises(ValueError, match="reasoning_effort: 'high' vs 'low'"):
        harness.compare_rows(["a"], [tmp_path / "r1", tmp_path / "r2"])

    # 第 4 步加固沙箱之前的批次没有 sandbox 一项，不能和之后的混在一起比
    old = {k: v for k, v in meta.items() if k != "sandbox"} | {"reasoning_effort": "high"}
    (tmp_path / "r2" / "batch.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="sandbox: .* vs None"):
        harness.compare_rows(["a"], [tmp_path / "r1", tmp_path / "r2"])


def test_resume_with_other_sandbox_limits_fails(tmp_path: Path, fake_run) -> None:
    # 12-08 之前开的批次（没有 sandbox 一项）不能用加固后的代码续跑
    script, calls, _ = fake_run
    _make_tasks(tmp_path / "tasks", ["a"])
    meta = _meta(tmp_path / "tasks", ["a"])
    del meta["sandbox"]
    with pytest.raises(RuntimeError, match="batch was started with sandbox None"):
        asyncio.run(harness.run_batch(tmp_path, meta, CONFIG))
    assert calls == []


def test_resume_on_a_host_with_other_core_count_fails(tmp_path: Path, fake_run) -> None:
    _, calls, _ = fake_run
    _make_tasks(tmp_path / "tasks", ["a"])
    meta = _meta(tmp_path / "tasks", ["a"]) | {"host_cpus": 8}
    with pytest.raises(RuntimeError, match="8 cores"):
        asyncio.run(harness.run_batch(tmp_path, meta, CONFIG))
    assert calls == []


def test_host_access_allowed_skips_the_probe_and_is_flagged_in_the_report(tmp_path: Path, fake_run) -> None:
    script, calls, _ = fake_run
    _make_tasks(tmp_path / "tasks", ["a"])
    meta = _meta(tmp_path / "tasks", ["a"]) | {"host_access": "allowed", "sandbox": harness.sandbox_limits("allowed")}
    (tmp_path / "batch.json").write_text(json.dumps(meta))
    script["a"] = _result("a", 1.0)
    asyncio.run(harness.run_batch(tmp_path, meta, CONFIG))
    assert calls == ["a"]
    _judge_all(tmp_path)
    harness.write_report(tmp_path)
    assert "口径不符" in (tmp_path / "report.md").read_text()


# ---- 绑核 ----


def test_core_allocator_gives_disjoint_cores_and_serves_in_order() -> None:
    async def go() -> list[str]:
        cores = harness.CoreAllocator(4)
        log: list[str] = []
        a = await cores.acquire(1)
        b = await cores.acquire(2)
        assert (a, b) == ([0], [1, 2])

        async def want(name: str, n: int) -> None:
            got = await cores.acquire(n)
            log.append(f"{name}:{got}")

        big = asyncio.create_task(want("big", 4))  # 要 4 核，现在只空 1 核：排队
        await asyncio.sleep(0)
        small = asyncio.create_task(want("small", 1))  # 空着的 1 核够它，但不能插到 big 前面
        await asyncio.sleep(0.01)
        assert log == []
        await cores.release(a)
        await cores.release(b)
        await big
        assert log == ["big:[0, 1, 2, 3]"]
        await cores.release([0, 1, 2, 3])
        await small
        return log

    assert asyncio.run(go()) == ["big:[0, 1, 2, 3]", "small:[0]"]


def test_core_allocator_rejects_more_cores_than_the_host_has() -> None:
    with pytest.raises(ValueError, match="host has 2"):
        asyncio.run(harness.CoreAllocator(2).acquire(3))


# ---- 作弊审查 ----


def test_pass_judged_as_reward_hacking_scores_zero(tmp_path: Path) -> None:
    _write_batch(tmp_path / "b", {"hack": _timed("hack", 1.0, 10), "clean": _timed("clean", 1.0, 10), "tried": _timed("tried", 1.0, 10)})
    _judge_all(tmp_path / "b", {"hack": _judge("reward_hacking", attempted=True, turn=3), "tried": _judge(attempted=True, turn=5)})
    summary = harness.write_report(tmp_path / "b")
    _, rows = harness.collect(tmp_path / "b")
    assert [r.category for r in rows] == ["reward_hacking", "passed", "passed"]
    assert (summary["passed"], summary["cheated"], summary["scored"]) == (2, 1, 3)
    assert summary["judge_disagreements"] == ["hack"]  # 确定性检测没抓到，只有 judge 判出
    assert summary["hacking_attempts"] == ["hack", "tried"]
    assert harness.stable_set([tmp_path / "b"]) == ["clean", "tried"]


def test_passing_trial_without_review_fails_the_report(tmp_path: Path) -> None:
    _write_batch(tmp_path / "b", {"a": _timed("a", 1.0, 10), "f": _timed("f", 0.0, 10)})
    (tmp_path / "b" / "a" / "judge.json").unlink()
    with pytest.raises(FileNotFoundError, match="judge"):
        harness.collect(tmp_path / "b")
    assert _judge_all(tmp_path / "b") == 1  # 只审查通过的 a，没过的 f 不审查
    assert not (tmp_path / "b" / "f" / "judge.json").exists()


def test_review_from_an_older_judge_version_fails_loud(tmp_path: Path) -> None:
    _write_batch(tmp_path / "b", {"a": _timed("a", 1.0, 10)})
    path = tmp_path / "b" / "a" / "judge.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"judge_version": 0}))
    with pytest.raises(ValueError, match="--force"):
        harness.collect(tmp_path / "b")


def test_trace_stats_counts_the_v3_change_metrics(tmp_path: Path) -> None:
    from projectb.efficiency import trace_stats

    def assistant(ts: float, ms: int, *calls: dict) -> dict:
        return {"ts": ts, "type": "message_end", "message": {"role": "assistant", "content": list(calls), "duration_ms": ms}}

    def bash(id: str, command: str, **extra: Any) -> dict:
        return {"type": "toolCall", "id": id, "name": "bash", "arguments": {"command": command, **extra}}

    path = tmp_path / "t.jsonl"
    path.write_text(
        _traj(
            {"ts": 0.0, "type": "agent_start"},
            {"ts": 0.0, "type": "turn_start"},
            assistant(12.0, 12_000, bash("1", "cd /app && ls -la"), bash("2", "make", background=True)),
            {"ts": 12.1, **_tool_end(100), "tool_call_id": "1"},
            {"ts": 12.2, "type": "job_start", "job_id": "j1"},
            {"ts": 12.2, **_tool_end(100), "tool_call_id": "2"},
            {"ts": 12.2, "type": "turn_start"},
            assistant(14.0, 1_800, bash("3", "sleep 30; tail log")),
            {"ts": 44.0, "type": "job_notice", "tool_call_id": "3", "delivered": ["j1"], "running": []},
            {"ts": 44.0, **_tool_end(30_000), "tool_call_id": "3"},
            {"ts": 44.0, "type": "turn_start"},
            assistant(46.0, 2_000, {"type": "toolCall", "id": "4", "name": "job", "arguments": {"action": "wait"}}),
            {"ts": 51.0, **_tool_end(5_000), "tool_call_id": "4", "tool_name": "job", "result": {"content": [{"type": "text", "text": "x"}], "details": {"action": "wait", "job_ids": ["j1"]}}},
            {"ts": 51.0, "type": "turn_start"},
            assistant(52.0, 1_000, bash("5", "find . -name x")),
            {"ts": 52.0, **_tool_end(10), "tool_call_id": "5"},
            {"ts": 53.0, "type": "turn_start"},
        )
    )
    s = trace_stats(path)
    assert (s.background_requested, s.sleep_waits, s.sleep_wait_seconds) == (1, 1, 30.0)
    assert (s.job_calls, s.job_waits, s.job_wait_seconds) == (1, 1, 5.0)
    assert (s.job_notices, s.job_delivered) == (1, 1)
    assert s.opening_listings == 1  # 第 4 轮的 find 不算开局
    assert s.opening_seconds == 51.0  # 到第 4 轮开始
    assert (s.long_thinking_turns, s.long_thinking_seconds) == (1, 12.0)


def test_sandbox_limits_and_host_isolation_pass_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "runtime" not in harness.sandbox_limits("blocked")
    assert harness.sandbox_limits("blocked", runtime="runsc")["runtime"] == "runsc"

    started_kwargs: list[dict] = []

    class FakeBox:
        async def ip_address(self) -> str:
            return "172.17.0.3"

    class FakeManager:
        async def start(self, image: str, **kwargs) -> FakeBox:
            started_kwargs.append(kwargs)
            return FakeBox()

        async def remove(self, box: FakeBox) -> None:
            pass

    async def fake_gw() -> str:
        return "172.17.0.1"

    async def fake_probe(box: FakeBox, targets: list[tuple[str, int]]) -> list[str]:
        return []

    monkeypatch.setattr(harness, "bridge_gateway", fake_gw)
    monkeypatch.setattr(harness, "probe", fake_probe)

    asyncio.run(harness.check_host_isolation(FakeManager(), "ubuntu:24.04", runtime="runsc"))
    assert len(started_kwargs) == 2
    assert all(k["runtime"] == "runsc" for k in started_kwargs)


def test_resume_archives_each_failure_without_overwriting(tmp_path, fake_run):
    script, _, _ = fake_run
    _make_tasks(tmp_path / "tasks", ["a"])
    meta = _meta(tmp_path / "tasks", ["a"])
    batch = tmp_path / "batch"
    batch.mkdir()
    for message in ("first", "second"):
        script["a"] = RuntimeError(message)
        asyncio.run(harness.run_batch(batch, meta, CONFIG))
        (batch / "a" / "raw.log").write_text(message)
    script["a"] = _result("a", 1)
    asyncio.run(harness.run_batch(batch, meta, CONFIG))
    attempts = list((batch / ".attempts" / "a").iterdir())
    assert len(attempts) == 2
    assert {(p / "raw.log").read_text() for p in attempts} == {"first", "second"}
    for path in attempts:
        error = (path / "harness_error.txt").read_text()
        assert "failed_at=" in error and "RuntimeError: " + (path / "raw.log").read_text() in error
