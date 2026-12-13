"""无 Docker 的会话层故障注入；容器归属和删除采用真实 SandboxManager。"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from projectb import lifecycle
from projectb.lifecycle import SandboxManager
from projectb.sandbox import CommandBackgrounded, DockerSandbox, SandboxError
from projectb.sandbox_sessions import MAX_BYTES, SessionManager


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(lifecycle, "list_owned", AsyncMock(return_value=[]))
    manager = SandboxManager(owner_dir=tmp_path, idle_timeout_s=float("inf"))
    boxes = []

    async def start(image, **kwargs):
        box = DockerSandbox(str(len(boxes)))
        box.remove = AsyncMock()
        box.write_file = AsyncMock()
        box.run_internal = AsyncMock()
        boxes.append(box)
        return box

    monkeypatch.setattr(DockerSandbox, "start", staticmethod(start))
    clock = SimpleNamespace(now=0)
    events = []
    sessions = SessionManager(manager, idle_s=5, lifetime_s=60, clock=lambda: clock.now, emit=events.append)
    return SimpleNamespace(manager=manager, sessions=sessions, clock=clock, boxes=boxes, events=events)


async def sid(env):
    return (await env.sessions.create())["session_id"]


def test_background_job_not_idle_or_permanent(env):
    async def scenario():
        async with env.manager:
            key = await sid(env)
            box = env.boxes[0]
            box.exec = AsyncMock(side_effect=CommandBackgrounded(
                pid=7, exec_id="abc", output_path="out", exit_code_path="rc", seconds=0,
            ))
            result = await env.sessions.run(key, "test.py", True)
            assert result["job_id"] == "j1" and box.busy == 0
            env.clock.now = 9
            box.run_internal.return_value = (0, b"running - 1 0 YQ==\n")
            await env.sessions.reap()
            box.remove.assert_not_awaited()
            # 管理员检查不消耗客户端未读字节，也不刷新最后一次客户端活动时间。
            box.run_internal.return_value = (0, b"exited 0 1 0 YQ==\n")
            await env.sessions.reap()
            assert box.run_internal.await_args.args[1][-1] == "0"
            box.remove.assert_awaited_once()
            assert env.events[-1]["reason"] == "idle"
    asyncio.run(scenario())


def test_observation_failure_does_not_evict_live_job_but_deadline_wins(env):
    async def scenario():
        async with env.manager:
            key = await sid(env)
            box = env.boxes[0]
            box.exec = AsyncMock(side_effect=CommandBackgrounded(
                pid=9, exec_id="xyz", output_path="out", exit_code_path="rc", seconds=0,
            ))
            await env.sessions.run(key, "test.py", True)
            env.clock.now = 6
            box.run_internal.side_effect = SandboxError("daemon unavailable")
            await env.sessions.reap()
            box.remove.assert_not_awaited()
            env.clock.now = 61
            await env.sessions.reap()
            box.remove.assert_awaited_once()
            assert env.events[-1]["reason"] == "lifetime"
    asyncio.run(scenario())


def test_cancelled_waiter_does_not_cancel_owner_and_disconnect_blocks_new_requests(env):
    async def scenario():
        async with env.manager:
            key, other = await sid(env), await sid(env)
            started, unblock = asyncio.Event(), asyncio.Event()

            async def hold(*args):
                started.set()
                await unblock.wait()

            box = env.boxes[0]
            box.write_file.side_effect = hold
            active = asyncio.create_task(env.sessions.write(key, "x", "one"))
            await started.wait()
            waiter = asyncio.create_task(env.sessions.write(key, "x", "two"))
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert await env.sessions.write(other, "x", "three") == {"bytes": 5}
            env.clock.now = 9
            await env.sessions.reap()
            box.remove.assert_not_awaited()
            queued = asyncio.create_task(env.sessions.write(key, "x", "four"))
            await asyncio.sleep(0)
            closing = asyncio.create_task(env.sessions.close(key))
            await asyncio.sleep(0)
            with pytest.raises(ValueError, match="closed"):
                await env.sessions.read(key, "x")
            unblock.set()
            assert await active == {"bytes": 3}
            with pytest.raises(ValueError, match="closed"):
                await queued
            assert await closing == {"closed": True}
            assert await env.sessions.close(key) == {"closed": False}
            box.write_file.assert_awaited_once()
            box.remove.assert_awaited_once()
    asyncio.run(scenario())


def test_cancel_active_request_closes_only_that_session(env):
    async def scenario():
        async with env.manager:
            a, b = await sid(env), await sid(env)
            started = asyncio.Event()

            async def hold(*args):
                started.set()
                await asyncio.Event().wait()

            env.boxes[0].write_file.side_effect = hold
            task = asyncio.create_task(env.sessions.write(a, "x", "data"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(ValueError, match="closed"):
                await env.sessions.write(a, "x", "data")
            await env.sessions.reap()
            env.boxes[0].remove.assert_awaited_once()
            assert await env.sessions.write(b, "x", "still alive") == {"bytes": 11}
    asyncio.run(scenario())


def test_failed_delete_retains_capacity_until_retry(env):
    async def scenario():
        async with env.manager:
            env.sessions.max_sessions = 1
            key = await sid(env)
            env.boxes[0].remove.side_effect = [SandboxError("offline"), None]
            with pytest.raises(SandboxError):
                await env.sessions.close(key)
            with pytest.raises(RuntimeError, match="Too many"):
                await sid(env)
            with pytest.raises(ValueError, match="closed"):
                await env.sessions.read(key, "x")
            await env.sessions.reap()
            assert await sid(env) != key
            assert env.boxes[0].remove.await_count == 2
    asyncio.run(scenario())


def test_inflight_create_reserves_capacity_and_cancel_releases_it(env, monkeypatch):
    async def scenario():
        async with env.manager:
            env.sessions.max_sessions = 1
            started = asyncio.Event()
            original = DockerSandbox.start

            async def block(*args, **kwargs):
                started.set()
                await asyncio.Event().wait()

            monkeypatch.setattr(DockerSandbox, "start", staticmethod(block))
            task = asyncio.create_task(sid(env))
            await started.wait()
            with pytest.raises(RuntimeError, match="Too many"):
                await sid(env)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            monkeypatch.setattr(DockerSandbox, "start", staticmethod(original))
            assert await sid(env)
    asyncio.run(scenario())


def test_text_limits_and_single_component_names(env):
    async def scenario():
        async with env.manager:
            key = await sid(env)
            for name in ("", "/tmp/x", "../x", "a/b", "-a", "a b.py", "x;two.py", "a\n.py", "x" * 129):
                with pytest.raises(ValueError):
                    await env.sessions.write(key, name, "")
            with pytest.raises(ValueError):
                await env.sessions.run(key, "test.txt")
            with pytest.raises(ValueError):
                await env.sessions.job(key, "j1", 31)
            with pytest.raises(ValueError, match="64 KiB"):
                await env.sessions.write(key, "x", "汉" * (MAX_BYTES // 3 + 1))
            box = env.boxes[0]
            box.write_file.assert_not_awaited()
            assert await env.sessions.write(key, "file.txt", "你好") == {"bytes": 6}
            box.run_internal.return_value = (0, b"x" * (MAX_BYTES + 1))
            with pytest.raises(ValueError, match="64 KiB"):
                await env.sessions.read(key, "x")
            assert box.run_internal.await_args.args[1] == ["/tmp/work/x", str(MAX_BYTES + 1)]
    asyncio.run(scenario())


def test_session_lifetime_bounds_active_call(env):
    async def scenario():
        async with env.manager:
            env.sessions.lifetime_s = .05
            key = await sid(env)

            async def hang(*args):
                await asyncio.Event().wait()

            env.boxes[0].write_file.side_effect = hang
            with pytest.raises(TimeoutError):
                await env.sessions.write(key, "x", "data")
            await env.sessions.reap()
            env.boxes[0].remove.assert_awaited_once()
    asyncio.run(scenario())


def test_nonzero_python_exit_is_recorded_without_output(env):
    from projectb.sandbox import ExecResult

    async def scenario():
        async with env.manager:
            key = await sid(env)

            async def fail(*args, on_data, **kwargs):
                on_data(b"private text")
                return ExecResult(exit_code=1, output_path="script.log")

            env.boxes[0].exec = fail
            result = await env.sessions.run(key, "test.py")
            assert result["ok"] is False and "private text" in result["output"]
            assert env.events[-1]["ok"] is False and "private text" not in repr(env.events)
    asyncio.run(scenario())
