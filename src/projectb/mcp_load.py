"""Step 10: 只对本地 Sandbench stdio 服务发固定、限量的 Python 会话。

每个请求一条预先登记的记录。绝对到达时刻与完成速度无关；只有已接纳的请求
才会创建协程，协程数至多 workers + queue。客户端排队、MCP 往返、创建、
写文件和第一条命令都计入延迟。销毁占用 worker，但不计入首条命令的延迟。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .lifecycle import list_owned
from .mcp_smoke import PROGRAM
from .sandbox_mcp import check_local_engine
from .sandbox_sessions import IMAGE

OUTCOMES = ("ok", "rejected", "timeout", "failed", "unfinished")


@dataclass(frozen=True)
class Plan:
    rate: float = 2
    count: int = 12
    workers: int = 2
    queue: int = 2
    timeout_s: float = 10
    drain_s: float = 15

    def __post_init__(self):
        if not (0.5 <= self.rate <= 5 and 1 <= self.count <= 48 and self.count / self.rate <= 60):
            raise ValueError("rate 0.5–5/s, count 1–48, planned window at most 60 s")
        if not (1 <= self.workers <= 4 and 0 <= self.queue <= 8):
            raise ValueError("workers 1–4, queue 0–8")
        if not (0.1 <= self.timeout_s <= 30 and 0 <= self.drain_s <= 30):
            raise ValueError("timeout 0.1–30 s, drain 0–30 s")


@dataclass
class Request:
    index: int
    planned_s: float
    arrived_s: float | None = None
    started_s: float | None = None
    first_return_s: float | None = None
    finished_s: float | None = None
    pool_hit: bool | None = None
    outcome: str = "unfinished"
    phase: str = "scheduled"
    error: str | None = None
    cleanup: str = "not_started"


class CapacityRejected(Exception):
    pass


class ToolFailure(Exception):
    pass


async def _call(client: ClientSession, tool: str, **args) -> dict:
    result = await client.call_tool(f"sandbox_{tool}", args)
    if result.isError or result.structuredContent is None:
        # 服务端返回的是 FastMCP 工具错误；不把原文（可能含敏感内容）写进统计。
        if tool == "create" and any("Too many sessions" in getattr(c, "text", "") for c in result.content):
            raise CapacityRejected
        raise ToolFailure
    return result.structuredContent


async def _cleanup(client: ClientSession, row: Request, creation: asyncio.Task) -> None:
    try:
        # 请求超时后仍接收迟到的会话 ID，只用于关闭，绝不继续执行负载。
        async with asyncio.timeout(5):
            created = await creation
            row.pool_hit = created.get("pool_hit")
            row.cleanup = "pending"
            closed = await _call(client, "close", session_id=created["session_id"])
            if not closed["closed"]:
                raise ToolFailure
        row.cleanup = "ok"
    except CapacityRejected:
        row.cleanup = "not_started"
    except Exception as exc:
        row.cleanup = type(exc).__name__


async def _attempt(client: ClientSession, row: Request, slots: asyncio.Semaphore, start: float, plan: Plan, followup=None):
    loop = asyncio.get_running_loop()
    deadline = start + row.planned_s + plan.timeout_s
    creation = None
    acquired = False
    result = "failed"
    try:
        async with asyncio.timeout_at(deadline):
            row.phase = "queue"
            await slots.acquire()
            acquired = True
            row.started_s = loop.time() - start
            if loop.time() >= deadline:
                raise TimeoutError
            row.phase = "create"
            row.cleanup = "unknown"
            creation = asyncio.create_task(_call(client, "create"))
            created = await asyncio.shield(creation)
            sid = created["session_id"]
            row.pool_hit = created["pool_hit"]
            row.cleanup = "pending"
            row.phase = "write"
            await _call(client, "write", session_id=sid, name="input.txt", text="3")
            await _call(client, "write", session_id=sid, name="calc.py", text=PROGRAM)
            row.phase = "run"
            reply = await _call(client, "run_python", session_id=sid, name="calc.py")
            row.first_return_s = loop.time() - start
            if row.first_return_s > row.planned_s + plan.timeout_s:
                raise TimeoutError
            if not reply["ok"] or reply["job_id"] is not None or reply["output"].strip() != "9":
                raise ToolFailure
            if followup is not None:
                row.phase = "followup"
                await followup(client, sid)
            result = "ok"
    except CapacityRejected:
        result, row.error, row.cleanup = "rejected", "server_capacity", "not_started"
    except TimeoutError:
        result, row.error = "timeout", "deadline"
    except Exception as exc:
        row.error = type(exc).__name__
    finally:
        try:
            if creation is not None and (not creation.done() or creation.exception() is None):
                # 排空截止可能落在超时清理期间。保留 unfinished 判定，等有界清理结束再释放槽位。
                cleanup = asyncio.create_task(_cleanup(client, row, creation))
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise
                if result == "ok" and row.cleanup != "ok":
                    result, row.error, row.phase = "failed", "cleanup", "close"
        finally:
            if acquired:
                slots.release()
    row.finished_s = loop.time() - start
    row.outcome = result


async def run_schedule(client: ClientSession, plan: Plan) -> tuple[list[Request], float]:
    rows = [Request(i, i / plan.rate) for i in range(plan.count)]
    return await _run_rows(client, plan, rows)


async def _run_rows(client, plan, rows, followup=None):
    loop = asyncio.get_running_loop()
    slots = asyncio.Semaphore(plan.workers)
    tasks: list[asyncio.Task] = []
    start = loop.time()
    cutoff = start + plan.count / plan.rate + plan.drain_s
    try:
        for row in rows:
            # 即便已迟到也让出一次控制权，让就绪的请求完成，不额外累积 sleep 漂移。
            await asyncio.sleep(max(0.0, start + row.planned_s - loop.time()))
            now = loop.time()
            if now >= cutoff:
                break
            row.arrived_s = now - start
            if row.arrived_s >= row.planned_s + plan.timeout_s:
                row.outcome, row.error, row.finished_s = "timeout", "late_arrival", row.arrived_s
            elif sum(not t.done() for t in tasks) >= plan.workers + plan.queue:
                row.outcome, row.error, row.finished_s = "rejected", "queue_full", row.arrived_s
            else:
                row.phase = "queue"
                tasks.append(asyncio.create_task(_attempt(client, row, slots, start, plan, followup)))
        if tasks:
            await asyncio.wait(tasks, timeout=max(0, cutoff - loop.time()))
        # 统计截止时尚未完成的请求，不能因取消时顺带做完清理而计成成功。
        for row in rows:
            if row.finished_s is None or row.finished_s > cutoff - start:
                row.outcome, row.error = "unfinished", "drain_cutoff"
        elapsed = max(plan.count / plan.rate, min(loop.time(), cutoff) - start)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for exc in results:
            if isinstance(exc, BaseException) and not isinstance(exc, asyncio.CancelledError):
                raise exc
    return rows, elapsed


def summarize(plan: Plan, rows: list[Request], elapsed_s: float) -> dict:
    counts = Counter(r.outcome for r in rows)
    if len(rows) != plan.count or set(counts) - set(OUTCOMES):
        raise ValueError("Incomplete or invalid request ledger")
    first = sorted((r.first_return_s - r.planned_s) * 1000 for r in rows if r.outcome == "ok")
    window = plan.count / plan.rate
    return {
        "counts": {name: counts[name] for name in OUTCOMES},
        "window_s": window, "elapsed_s": elapsed_s, "offered_per_s": plan.rate,
        "arrived_in_window_per_s": sum(r.arrived_s is not None and r.arrived_s < window for r in rows) / window,
        "ok_per_s": counts["ok"] / elapsed_s, "success_fraction": counts["ok"] / plan.count,
        "first_command_ms": {
            "n": len(first),
            **{f"p{p}": round(first[math.ceil(len(first) * p / 100) - 1], 3) if first else None for p in (50, 95, 99)},
        },
        "cleanup_errors": sum(r.cleanup not in {"ok", "not_started", "unknown", "pending"} for r in rows),
        "pool_hits": sum(r.pool_hit is True for r in rows),
        "pool_misses": sum(r.pool_hit is False for r in rows),
    }


async def measure(plan: Plan, pool: int, out: Path) -> None:
    if await list_owned():
        raise RuntimeError("Existing Sandbench containers: use an idle local engine")
    args = ["-m", "projectb.sandbox_mcp", "--pool-size", str(pool), "--metrics", str(out / f"server-{pool}.jsonl")]
    env = {k: os.environ[k] for k in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG") if k in os.environ}
    local = StdioServerParameters(command=sys.executable, args=args, env=env)
    async with stdio_client(local) as (reader, writer), ClientSession(reader, writer) as client:
        async with asyncio.timeout(90):
            await client.initialize()
            await client.list_tools()  # 排除客户端初始化和初次工具发现
        rows, elapsed = await run_schedule(client, plan)
        summary = summarize(plan, rows, elapsed)
        log = out / f"requests-{pool}.jsonl"
        log.write_text("".join(json.dumps(asdict(row)) + "\n" for row in rows))
        report = {
            "plan": asdict(plan), "pool_size": pool, "image": IMAGE, "summary": summary,
            "latency_definition": "nearest rank; ok only; scheduled arrival to first Python reply, including queue",
            "throughput_definition": "successful closed sessions / max(planned window, elapsed incl. drain)",
            "remaining_after_eof": None,
        }
        path = out / f"report-{pool}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
    report["remaining_after_eof"] = len(await list_owned())
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"pool={pool}: {json.dumps(summary)}", flush=True)
    if report["remaining_after_eof"]:
        raise RuntimeError("Containers remain after disconnect; stop and inspect")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=float, default=2, help="scheduled sessions/second [0.5, 5]")
    parser.add_argument("--count", type=int, default=12, help="1–48 sessions per condition")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--queue", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=10)
    parser.add_argument("--drain-s", type=float, default=15)
    parser.add_argument("--mode", choices=("both", "cold", "warm"), default="both")
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    try:
        plan = Plan(**args)
    except ValueError as exc:
        parser.error(str(exc))
    await check_local_engine()
    Path("runs").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="step10-", dir="runs"))
    print(f"Artifacts: {out}", flush=True)
    for pool in {"both": (0, 2), "cold": (0,), "warm": (2,)}[mode]:
        await measure(plan, pool, out)


if __name__ == "__main__":
    asyncio.run(main())
