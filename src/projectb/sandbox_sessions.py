"""本地 stdio 连接内的有状态 Python 沙箱，不改变评测 harness 或 agent loop。

一个连接一个 SessionManager，一个会话一个容器和一份作业表。后台命令不占
ProcessSandbox.busy，因此会话层决定何时空闲；容器归属、迟到和删除重试仍由
ManagedSandboxes 负责。服务关闭时不允许跨连接恢复。
"""
from __future__ import annotations

import asyncio
import re
import secrets
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from .lifecycle import ManagedSandboxes
from .pool import SandboxPool
from .sandbox import ProcessSandbox
from .tools.bash import create_bash_tool
from .tools.jobs import JobManager

IMAGE = "python:3.12-slim-bookworm"
LIMITS = {"memory_mb": 512, "network": "none"}
MAX_BYTES = 64 * 1024
COMMAND_SECONDS = 120

# 路径和读取上限均在容器内落实，不把任意大小的文件先装入宿主机内存。
_READ = '[[ -f "$1" && ! -L "$1" ]] || exit 2; head -c "$2" -- "$1"'


def _filename(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", name):
        raise ValueError("Use a single filename (ASCII letters, digits, underscores, dots or hyphens)")
    return "/tmp/work/" + name


@dataclass
class _Session:
    number: int
    box: ProcessSandbox
    jobs: JobManager
    arrival: float
    last_used: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closing: bool = False
    first_run: bool = True
    run_ok: bool | None = None


class SessionManager:
    def __init__(
        self, manager: ManagedSandboxes, *, pool: SandboxPool | None = None,
        max_sessions: int = 8, idle_s: float = 600, lifetime_s: float = 3600,
        emit: Callable[[dict], None] | None = None, clock: Callable[[], float] = time.monotonic,
    ):
        self.manager = manager
        self.pool = pool
        self.max_sessions = max_sessions
        self.idle_s = idle_s
        self.lifetime_s = lifetime_s
        self.clock = clock
        self.emit = emit or (lambda _event: None)
        self._sessions: dict[str, _Session] = {}
        self._creating = self._sequence = 0

    def _event(self, event: str, number: int, **fields) -> None:
        # 只记连接内序号，不记 session_id、文件名、代码、输出和错误正文。
        self.emit({"event": event, "seq": number, "t": self.clock(), "active": len(self._sessions), **fields})

    async def create(self) -> dict:
        self._sequence += 1
        number = self._sequence
        arrival = self.clock()
        if len(self._sessions) + self._creating >= self.max_sessions:
            self._event("rejected", number)
            raise RuntimeError("Too many sessions; close one first")
        # 预留名额与计数检查之间无 await，两个并发 create 不会同时抢到最后一个名额。
        self._creating += 1
        try:
            if self.pool is None:
                box, hit = await self.manager.start(IMAGE, **LIMITS), False
            else:
                box, hit = await self.pool.acquire(IMAGE, **LIMITS)
        except BaseException as exc:
            self._event("create_failed", number, error=type(exc).__name__)
            raise
        finally:
            self._creating -= 1
        key = secrets.token_urlsafe(24)
        self._sessions[key] = _Session(number, box, JobManager(box), arrival, self.clock())
        self._event("created", number, arrival=arrival, pool_hit=hit, acquire_s=self.clock() - arrival)
        return {"session_id": key, "pool_hit": hit}

    def _lookup(self, key: str) -> _Session:
        session = self._sessions.get(key)
        if session is None or session.closing:
            raise ValueError("Unknown or closed session")
        return session

    @asynccontextmanager
    async def _use(self, key: str, operation: str) -> AsyncIterator[_Session]:
        session = self._lookup(key)
        arrival = self.clock()
        async with session.lock:
            self._lookup(key)  # 等锁期间可能已开始关闭
            started = self.clock()
            remaining = session.arrival + self.lifetime_s - started
            if remaining <= 0:
                session.closing = True
                raise ValueError("Session expired")
            error = None
            try:
                async with asyncio.timeout(remaining):
                    yield session
            except BaseException as exc:
                error = type(exc).__name__
                # 正在执行的请求被取消时，结果可能不确定。封闭会话，下一轮整箱回收。
                # 等待锁时被取消尚未产生副作用，并不关闭正在工作的会话。
                if isinstance(exc, (asyncio.CancelledError, TimeoutError)):
                    session.closing = True
                raise
            finally:
                ended = self.clock()
                timing = {"arrival": arrival, "wait_s": started - arrival, "duration_s": ended - arrival,
                          "gap_s": max(0.0, arrival - session.last_used), "error": error}
                if operation == "run":
                    timing["ok"] = session.run_ok
                    session.run_ok = None
                if operation == "run" and session.first_run:
                    # 包含客户端写文件和思考；压测时另计计划到达时刻。
                    timing["first_run_s"] = ended - session.arrival
                    session.first_run = False
                session.last_used = ended
                self._event(operation, session.number, **timing)

    async def write(self, key: str, name: str, text: str) -> dict:
        path = _filename(name)
        data = text.encode()
        if len(data) > MAX_BYTES:
            raise ValueError("File exceeds 64 KiB")
        async with self._use(key, "write") as session:
            await session.box.write_file(path, data)
            return {"bytes": len(data)}

    async def read(self, key: str, name: str) -> dict:
        path = _filename(name)
        async with self._use(key, "read") as session:
            rc, data = await session.box.run_internal(_READ, [path, str(MAX_BYTES + 1)])
            if rc:
                raise ValueError("Not a readable regular file")
            if len(data) > MAX_BYTES:
                raise ValueError("File exceeds 64 KiB")
            return {"text": data.decode()}

    async def run(self, key: str, name: str, background: bool = False) -> dict:
        _filename(name)
        if not name.endswith(".py"):
            raise ValueError("Only .py files can be run")
        async with self._use(key, "run") as session:
            if len(session.jobs.jobs) >= 32:
                raise RuntimeError("Session job limit reached; create a new session")
            tool = create_bash_tool(session.box, session.jobs)
            result = await tool.execute("mcp", {
                "command": f"cd /tmp/work && python -B ./{name}",
                "timeout": COMMAND_SECONDS, "background": background,
            })
            session.run_ok = not result.is_error
            return {"ok": session.run_ok, "output": result.content[0].text,
                    "job_id": getattr(result.details, "job_id", None)}

    async def job(self, key: str, job_id: str, wait_s: int = 0) -> dict:
        if not 0 <= wait_s <= 30:
            raise ValueError("wait_s must be between 0 and 30 seconds")
        async with self._use(key, "job") as session:
            jobs = session.jobs.resolve([job_id])
            status, = await session.jobs.check(jobs, mode="wait" if wait_s else "status", wait_s=wait_s)
            return {"state": status.job.state, "exit_code": status.job.exit_code,
                    "timed_out": status.job.timed_out, "new_output": status.new_text}

    async def close(self, key: str, reason: str = "client") -> dict:
        session = self._sessions.get(key)
        if session is None:
            return {"closed": False}
        session.closing = True
        async with session.lock:
            if key not in self._sessions:
                return {"closed": False}
            try:
                await self.manager.remove(session.box)
            except BaseException as exc:
                self._event("cleanup_failed", session.number, error=type(exc).__name__)
                raise  # 不再接受新请求；下一轮重新尝试
            del self._sessions[key]
            self._event("closed", session.number, reason=reason, lifetime_s=self.clock() - session.arrival)
            return {"closed": True}

    async def _expire(self, key: str, session: _Session) -> None:
        if session.lock.locked():
            return
        now = self.clock()
        if session.closing:
            reason = "retry"
        elif now - session.arrival >= self.lifetime_s:
            reason = "lifetime"
        elif now - session.last_used >= self.idle_s:
            async with session.lock:
                # 有在等待锁的调用时，检查与实际取得锁之间可能已刷新活动时间。
                if session.closing or self.clock() - session.last_used < self.idle_s:
                    return
                running = [job for job in session.jobs.jobs.values() if job.state == "running"]
                if running:
                    # 不能拿 pending() 判断：还没通知过的已完成作业也算 pending。
                    async with asyncio.timeout(5):
                        states = await session.jobs.check(running, mark_seen=False)
                    if any(s.job.state == "running" for s in states):
                        return
                session.closing = True
            reason = "idle"
        else:
            return
        await self.close(key, reason)

    async def reap(self) -> None:
        async def one(key: str, session: _Session) -> None:
            try:
                await self._expire(key, session)
            except Exception as exc:
                self._event("sweep_failed", session.number, error=type(exc).__name__)

        await asyncio.gather(*(one(k, s) for k, s in list(self._sessions.items())))

    async def monitor(self, interval_s: float = 10) -> None:
        while True:
            await asyncio.sleep(interval_s)
            await self.reap()

    async def disconnect(self) -> None:
        # 即使某个删除失败也必须尝试其他会话，外层 ManagedSandboxes 退出时再次兜底。
        await asyncio.gather(*(self.close(key, "disconnect") for key in list(self._sessions)), return_exceptions=True)
