"""测试客户端时钟、排队和统计；不向外部系统发请求。"""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("mcp")
from mcp import StdioServerParameters
from mcp.client.stdio import stdio_client

import test_sandbox_mcp as fixture
from projectb import mcp_load
from projectb.mcp_load import Plan, Request, measure, run_schedule, summarize


def reply(**fields):
    return SimpleNamespace(isError=False, structuredContent=fields)


class Client:
    def __init__(self, *, first_s=0, close_s=0, fault=""):
        self.first_s, self.close_s, self.fault = first_s, close_s, fault
        self.created = self.closed = 0
        self.trace = []

    async def call_tool(self, name, args):
        self.trace.append(name)
        if name == "sandbox_create":
            if self.fault == "capacity":
                return SimpleNamespace(isError=True, structuredContent=None,
                                       content=[SimpleNamespace(text="Too many sessions; close one first")])
            self.created += 1
            return reply(session_id=f"secret-{self.created}", pool_hit=False)
        if name == "sandbox_write":
            if self.fault == "write":
                raise OSError("do not log private file names")
            return reply(bytes=len(args["text"]))
        if name == "sandbox_run_python":
            if args["session_id"] == "secret-1":
                await asyncio.sleep(self.first_s)
            return reply(ok=True, job_id=None, output="0" if self.fault == "wrong" else "9\n")
        if name == "sandbox_close":
            self.closed += 1
            await asyncio.sleep(self.close_s)
            return reply(closed=self.fault != "close")
        raise AssertionError(name)


def collect(client, **kwargs):
    plan = Plan(**kwargs)
    rows, elapsed = asyncio.run(run_schedule(client, plan))
    report = summarize(plan, rows, elapsed)
    assert sum(report["counts"].values()) == plan.count
    return rows, report


def test_absolute_arrivals_queue_wait_and_rejection():
    client = Client(first_s=.9)
    rows, report = collect(client, count=4, rate=5, workers=1, queue=1)
    assert [r.planned_s for r in rows] == [0, .2, .4, .6]
    assert [r.outcome for r in rows] == ["ok", "ok", "rejected", "rejected"]
    assert [r.error for r in rows[2:]] == ["queue_full", "queue_full"]
    assert rows[3].arrived_s < rows[0].first_return_s
    assert rows[1].started_s >= rows[0].finished_s
    assert rows[1].first_return_s - rows[1].planned_s > .5
    assert report["first_command_ms"]["p50"] > 500
    assert report["ok_per_s"] <= 2 / .8
    assert report["success_fraction"] == .5
    assert client.created == client.closed == 2


def test_zero_queue_is_not_unlimited():
    rows, report = collect(Client(first_s=.5), count=2, rate=5, workers=1, queue=0)
    assert rows[1].error == "queue_full"
    assert report["first_command_ms"]["n"] == 1


def test_close_uses_slot_but_not_first_latency_and_queued_deadline_skips_create():
    client = Client(close_s=.7)
    rows, report = collect(client, count=2, rate=5, workers=1, queue=1, timeout_s=.2)
    assert rows[0].outcome == "ok" and rows[0].finished_s - rows[0].first_return_s > .6
    assert rows[1].outcome == "timeout" and rows[1].phase == "queue"
    assert client.created == client.closed == 1
    assert report["first_command_ms"]["p99"] < 200
    assert report["elapsed_s"] >= .7


@pytest.mark.parametrize("timeout,drain,outcome", [
    (.1, 1, "timeout"), (1, 0, "unfinished"), (.1, 0, "unfinished"),
])
def test_late_create_releases_capacity(timeout, drain, outcome):
    class SlowCreate(Client):
        async def call_tool(self, name, args):
            result = await super().call_tool(name, args)
            if name == "sandbox_create":
                await asyncio.sleep(.3)  # 服务端已占用名额，响应晚于截止时间
            return result

    client = SlowCreate()
    rows, _ = collect(client, count=1, rate=5, timeout_s=timeout, drain_s=drain)
    assert rows[0].outcome == outcome
    assert client.created == client.closed == 1
    assert client.trace == ["sandbox_create", "sandbox_close"]
    assert rows[0].cleanup == "ok"


def test_inflight_timeout_closes_acquired_box():
    client = Client(first_s=2)
    rows, report = collect(client, count=1, rate=5, timeout_s=.1)
    assert rows[0].outcome == "timeout" and rows[0].phase == "run"
    assert report["first_command_ms"] == {"n": 0, "p50": None, "p95": None, "p99": None}
    assert client.created == client.closed == 1


def test_global_drain_preserves_unfinished_and_attempts_cleanup():
    client = Client(first_s=2)
    rows, report = collect(client, count=2, rate=5, workers=1, queue=1, drain_s=0)
    assert report["counts"]["unfinished"] == 2
    assert all(row.error == "drain_cutoff" and row.finished_s is None for row in rows)
    assert rows[0].cleanup == "ok" and rows[1].started_s is None
    assert client.created == client.closed == 1
    assert report["elapsed_s"] == pytest.approx(.4)
    assert report["ok_per_s"] == 0


@pytest.mark.parametrize("fault,outcome,reason", [
    ("capacity", "rejected", "server_capacity"),
    ("write", "failed", "OSError"),
    ("wrong", "failed", "ToolFailure"),
    ("close", "failed", "cleanup"),
])
def test_errors_are_sanitized_and_never_count_as_success(fault, outcome, reason):
    client = Client(fault=fault)
    rows, report = collect(client, count=1)
    assert rows[0].outcome == outcome and rows[0].error == reason
    assert report["counts"][outcome] == 1 and report["first_command_ms"]["n"] == 0
    assert report["cleanup_errors"] == int(fault == "close")
    assert "secret-" not in repr(rows) and "private file" not in repr(rows)
    assert client.created == client.closed


def test_nearest_rank_uses_planned_time_and_successes_only():
    rows = [Request(i, i, arrived_s=i + .005, first_return_s=i + .01 * (i + 1), outcome="ok") for i in range(4)]
    rows.append(Request(4, 4, arrived_s=4, outcome="failed"))
    report = summarize(Plan(count=5, rate=1), rows, 6)
    assert report["first_command_ms"] == {"n": 4, "p50": 20, "p95": 40, "p99": 40}
    assert report["ok_per_s"] == pytest.approx(4 / 6)
    assert report["arrived_in_window_per_s"] == 1
    with pytest.raises(ValueError):
        summarize(Plan(count=6, rate=1), rows, 6)


@pytest.mark.parametrize("bad", [
    {"rate": float("nan")}, {"rate": 6}, {"queue": -1}, {"workers": 5}, {"count": 49},
    {"rate": .5, "count": 48}, {"timeout_s": 0}, {"drain_s": float("inf")},
])
def test_refuse_unbounded_work(bad):
    with pytest.raises(ValueError):
        Plan(**bad)


@pytest.mark.parametrize("pool", [0, 2])
def test_sdk_subprocess_cold_and_warm_reports(tmp_path, monkeypatch, pool):
    # 复用第 9 步测试专用容器替身；真实的独立 SDK 客户端和服务端、固定 Python 算术程序。
    def start_fixture(spec):
        assert spec.args[:2] == ["-m", "projectb.sandbox_mcp"]
        child_args = [fixture.__file__, str(tmp_path), *spec.args[2:]]
        return stdio_client(StdioServerParameters(command=spec.command, args=child_args))

    monkeypatch.setattr(mcp_load, "stdio_client", start_fixture)
    monkeypatch.setattr(mcp_load, "list_owned", AsyncMock(return_value=[]))
    asyncio.run(measure(Plan(count=2, rate=5), pool, tmp_path))
    result = json.loads((tmp_path / f"report-{pool}.json").read_text())
    assert result["remaining_after_eof"] == 0
    assert result["summary"]["counts"]["ok"] == 2
    assert result["summary"]["pool_hits"] == (2 if pool else 0)
    records = [json.loads(line) for line in (tmp_path / f"requests-{pool}.jsonl").read_text().splitlines()]
    assert [r["planned_s"] for r in records] == [0, .2]
    assert all(r["cleanup"] == "ok" and "session_id" not in r for r in records)
    assert len(list(tmp_path.glob("box*/removed"))) == 2 + pool


def test_followup_keeps_slot_and_preserves_first_reply():
    async def scenario():
        client = Client()
        plan = Plan(count=2, rate=5, workers=1, queue=0)

        async def followup(client, sid):
            await asyncio.sleep(.1)
            assert sid == "secret-1"

        rows = [Request(0, 0), Request(1, .04)]
        rows, _ = await mcp_load._run_rows(client, plan, rows, followup)
        assert [r.outcome for r in rows] == ["ok", "rejected"]
        assert rows[0].finished_s - rows[0].first_return_s >= .09
        assert client.closed == 1

    asyncio.run(scenario())
