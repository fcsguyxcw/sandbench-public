"""官方 MCP 客户端，从独立进程经 stdio 做双会话冒烟，不调用模型或连接云 API。"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .lifecycle import list_owned
from .sandbox_mcp import check_local_engine

PROGRAM = """from pathlib import Path
value = int(Path('input.txt').read_text())
Path('result.txt').write_text(str(value ** 2))
print(value ** 2)
"""
SECOND = """import time
time.sleep(1)
""" + PROGRAM.replace("** 2", "** 3")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


async def exercise(server: StdioServerParameters) -> None:
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()
        names = {tool.name for tool in (await client.list_tools()).tools}
        require(names == {"sandbox_create", "sandbox_write", "sandbox_read", "sandbox_run_python",
                          "sandbox_job", "sandbox_close"}, "Unexpected MCP tools")

        async def call(tool: str, **args) -> dict:
            result = await client.call_tool("sandbox_" + tool, args)
            if result.isError or result.structuredContent is None:
                raise RuntimeError(f"{tool} failed: {result.content!r}")
            return result.structuredContent

        async def first(value: int) -> str:
            sid = (await call("create"))["session_id"]
            await call("write", session_id=sid, name="input.txt", text=str(value))
            await call("write", session_id=sid, name="calc.py", text=PROGRAM)
            result = await call("run_python", session_id=sid, name="calc.py")
            require(result["ok"] and result["job_id"] is None, "First run failed")
            return sid

        async def expect(sid: str, value: int) -> None:
            file = await call("read", session_id=sid, name="result.txt")
            require(file["text"] == str(value), "File lost or shared between sessions")

        a, b = await asyncio.gather(first(3), first(4))
        require(a != b, "Duplicate session IDs")
        await expect(a, 9)
        await expect(b, 16)
        await call("write", session_id=a, name="calc.py", text=SECOND)
        result = await call("run_python", session_id=a, name="calc.py", background=True)
        jid = result["job_id"]
        require(result["ok"] and jid is not None, "Did not observe background handoff")
        foreign = await client.call_tool("sandbox_job", {"session_id": b, "job_id": jid})
        require(foreign.isError, "A job leaked into B")
        job = await call("job", session_id=a, job_id=jid, wait_s=10)
        require(job["state"] == "exited" and job["exit_code"] == 0, "Background job failed")
        await expect(a, 27)
        require((await call("close", session_id=a))["closed"], "Close failed")
        closed = await client.call_tool("sandbox_read", {"session_id": a, "name": "result.txt"})
        require(closed.isError, "Closed session still accepts calls")
        await expect(b, 16)
        # 故意让 B 留到 stdio EOF，验证断开清理。


async def smoke(metrics: Path, pool_size: int) -> None:
    await check_local_engine()
    require(not await list_owned(), "Use a dedicated idle Docker engine; found Sandbench containers")
    require(not metrics.exists(), "Metrics output already exists")
    args = ["-m", "projectb.sandbox_mcp", "--pool-size", str(pool_size), "--metrics", str(metrics)]
    docker_env = {k: os.environ[k] for k in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG") if k in os.environ}
    async with asyncio.timeout(180):
        await exercise(StdioServerParameters(command=sys.executable, args=args, env=docker_env))
    require(not await list_owned(), "Containers left after client disconnect")
    events = [json.loads(line) for line in metrics.read_text().splitlines()]
    reasons = sorted(e["reason"] for e in events if e["event"] == "closed")
    require(reasons == ["client", "disconnect"], "Missing explicit or disconnect cleanup")
    require(not any(e["event"].endswith("_failed") for e in events), "See failure in metrics")
    if pool_size:
        require(any(e.get("pool_hit") for e in events), "No warm hits")
    print(f"PASS: two isolated MCP sessions, edit, background job, close and EOF; pool={pool_size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--pool-size", type=int, choices=(0, 1, 2, 4), default=0)
    args = parser.parse_args()
    asyncio.run(smoke(args.metrics, args.pool_size))
