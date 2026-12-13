"""一个本地 MCP stdio 客户端对应一个进程；没有 HTTP 入口、宿主机执行或文件挂载。"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import TextIO

from mcp.server.fastmcp import FastMCP

from .lifecycle import ManagedSandboxes, SandboxManager
from .pool import SandboxPool
from .sandbox import _docker
from .sandbox_sessions import IMAGE, LIMITS, SessionManager


def build_server(sessions: SessionManager) -> FastMCP:
    server = FastMCP("Sandbench", log_level="WARNING")

    @server.tool()
    async def sandbox_create() -> dict[str, object]:
        """Start an offline Python sandbox. Keep its session_id for subsequent calls."""
        return await sessions.create()

    @server.tool()
    async def sandbox_write(session_id: str, name: str, text: str) -> dict[str, object]:
        """Write a UTF-8 text file (single filename, at most 64 KiB) in this sandbox."""
        return await sessions.write(session_id, name, text)

    @server.tool()
    async def sandbox_read(session_id: str, name: str) -> dict[str, object]:
        """Read a UTF-8 text file from this sandbox (at most 64 KiB)."""
        return await sessions.read(session_id, name)

    @server.tool()
    async def sandbox_run_python(session_id: str, name: str, background: bool = False) -> dict[str, object]:
        """Run a .py file inside this sandbox. Check ok; a non-null job_id means it is still running."""
        return await sessions.run(session_id, name, background)

    @server.tool()
    async def sandbox_job(session_id: str, job_id: str, wait_s: int = 0) -> dict[str, object]:
        """Report job status and new output. Optionally wait up to 30 seconds."""
        return await sessions.job(session_id, job_id, wait_s)

    @server.tool()
    async def sandbox_close(session_id: str) -> dict[str, object]:
        """Delete this sandbox including its files and background jobs."""
        return await sessions.close(session_id)

    return server


async def serve(manager: ManagedSandboxes, pool_size: int = 0, metrics: TextIO | None = None) -> None:
    def emit(event: dict) -> None:
        if metrics is not None:
            try:
                print(json.dumps(event), file=metrics, flush=True)
            except OSError as exc:
                print(f"metrics unavailable: {type(exc).__name__}", file=sys.stderr)

    # 会话层单独判断前/后台活动；底层 manager 仍扫描迟到容器、重试删除和退出对账。
    async with manager, (SandboxPool(manager, pool_size) if pool_size else nullcontext()) as pool:
        if pool:
            await pool.warm(IMAGE, **LIMITS)
        sessions = SessionManager(manager, pool=pool, emit=emit)
        monitor = asyncio.create_task(sessions.monitor())
        try:
            await build_server(sessions).run_stdio_async()
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            await sessions.disconnect()


async def check_local_engine() -> None:
    # 标签与文件锁的归属判断要求 Docker 和 manager 共享同一台专用主机。
    _, endpoint, _ = await _docker("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
    if not endpoint.strip().startswith(b"unix://") or not os.environ.get("DOCKER_HOST", "unix://").startswith("unix://"):
        raise RuntimeError("Use a local Docker Unix socket, not a remote context")
    await _docker("image", "inspect", IMAGE, "--format", "{{.Id}}")  # 不自动拉镜像


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-size", type=int, choices=(0, 1, 2, 4), default=0)
    parser.add_argument("--metrics", type=Path, help="new local JSONL file; never overwrite existing files")
    parser.add_argument("--backend", choices=("docker", "oci"), default="docker")
    parser.add_argument("--runtime", choices=("runc", "runsc"))
    args = parser.parse_args()
    if args.backend == "oci":
        from .oci_service import OciService
        manager = OciService(IMAGE, memory_mb=LIMITS["memory_mb"], runtime=args.runtime or "runc")
    else:
        if args.runtime:
            parser.error("--runtime requires --backend oci")
        manager = SandboxManager(idle_timeout_s=float("inf"))
    await check_local_engine()
    with (args.metrics.open("x", encoding="utf-8") if args.metrics else nullcontext()) as metrics:
        await serve(manager, args.pool_size, metrics)


if __name__ == "__main__":
    asyncio.run(main())
