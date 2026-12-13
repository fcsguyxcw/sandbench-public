"""无需 Docker 的生命周期故障注入。"""
import asyncio
from unittest.mock import AsyncMock

import pytest

from projectb import lifecycle, sandbox
from projectb.lifecycle import SandboxManager, owner_alive
from projectb.sandbox import DockerSandbox, SandboxError


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(lifecycle, "list_owned", AsyncMock(return_value=[]))
    return SandboxManager(owner_dir=tmp_path, idle_timeout_s=30, scan_interval_s=3600)


@pytest.mark.parametrize("cancel", [False, True])
def test_unacknowledged_start_reaps_only_late_container(manager, monkeypatch, cancel):
    async def scenario():
        started = asyncio.Event()
        slow = AsyncMock()
        async def hang(*args):
            started.set()
            await asyncio.sleep(5)
        slow.communicate.side_effect = hang
        slow.kill = lambda: None
        monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=slow))
        monkeypatch.setattr(sandbox, "DOCKER_TIMEOUT_S", .03, raising=False)
        async with manager:
            task = asyncio.create_task(manager.start("slow"))
            await started.wait()
            with pytest.raises(asyncio.CancelledError if cancel else SandboxError):
                if cancel:
                    task.cancel()
                await asyncio.wait_for(task, .5)
            slow.wait.assert_awaited()
            docker = AsyncMock(return_value=(0, b"healthy\n", b""))
            monkeypatch.setattr(sandbox, "_docker", docker)
            healthy = await manager.start("ok")
            await manager.reap_idle()  # 第一次还看不见迟到容器
            lifecycle.list_owned.return_value = [
                ("foreign", "someone"), ("healthy", manager.owner_id), ("late", manager.owner_id)
            ]
            await manager.reap_idle()
            assert [c.args[2] for c in docker.await_args_list if c.args[0] == "rm"] == ["late"]
            assert healthy in manager._live
            lifecycle.list_owned.return_value = []
            await manager.remove(healthy)
    asyncio.run(scenario())


def test_remove_failure_keeps_ownership_and_blocks_new_requests(manager, monkeypatch):
    async def scenario():
        box = DockerSandbox("broken")
        monkeypatch.setattr(box, "remove", AsyncMock(side_effect=[SandboxError("offline"), None]))
        async with manager:
            manager._live.add(box)
            with pytest.raises(SandboxError, match="offline"):
                await manager.remove(box)
            assert box in manager._live
            with pytest.raises(SandboxError, match="remov"):
                await box.read_file("test")
            await manager.reap_idle()
            assert box not in manager._live
            assert box.remove.await_count == 2
    asyncio.run(scenario())


def test_manager_always_releases_lock(manager, monkeypatch):
    async def scenario():
        lifecycle.list_owned.side_effect = SandboxError("offline")
        with pytest.raises(SandboxError):
            async with manager:
                pytest.fail("unexpected entry")
        assert not owner_alive(manager.owner_id, manager.owner_dir)
        lifecycle.list_owned.side_effect = None
        bad, good = DockerSandbox("bad"), DockerSandbox("good")
        monkeypatch.setattr(bad, "remove", AsyncMock(side_effect=SandboxError("cannot remove")))
        monkeypatch.setattr(good, "remove", AsyncMock())
        with pytest.raises(SandboxError, match="cannot remove"):
            async with manager:
                manager._live.update([bad, good])
        good.remove.assert_awaited_once()
        assert not owner_alive(manager.owner_id, manager.owner_dir)
    asyncio.run(scenario())


def test_idle_reaper_and_user_remove_do_not_race(manager, monkeypatch):
    async def scenario():
        box = DockerSandbox("idle")
        box.last_active = 0
        gate = asyncio.Event()
        deleting = asyncio.Event()
        async def remove():
            deleting.set()
            await gate.wait()
        monkeypatch.setattr(box, "remove", AsyncMock(side_effect=remove))
        async with manager:
            manager._live.add(box)
            sweep = asyncio.create_task(manager.reap_idle())
            await deleting.wait()
            other = asyncio.create_task(manager.remove(box))
            await asyncio.sleep(0)
            try:
                with pytest.raises(SandboxError, match="reclaimed"):
                    await box.read_file("test")
                assert not other.done()
            finally:
                gate.set()
                await asyncio.gather(sweep, other)
            box.remove.assert_awaited_once()
    asyncio.run(scenario())


@pytest.mark.parametrize("operation", ["remove", "internal", "exec", "spawn"])
def test_stalled_operations_are_bounded(monkeypatch, operation):
    async def scenario():
        real = asyncio.create_subprocess_exec
        children = []

        async def stalled(*args, **kwargs):
            if operation == "spawn":
                await asyncio.sleep(5)
            if sandbox._KILL in args:
                return await real("true", **kwargs)
            proc = await real("sleep", "5", **kwargs)
            children.append(proc)
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", stalled)
        monkeypatch.setattr(sandbox, "DOCKER_TIMEOUT_S", .05)
        monkeypatch.setattr(sandbox, "INTERNAL_TIMEOUT_S", .05)
        monkeypatch.setattr(sandbox, "HARD_TIMEOUT_GRACE_S", .05)
        box = DockerSandbox("stalled")
        with pytest.raises(SandboxError, match="timed out"):
            async with asyncio.timeout(.6):
                if operation == "remove":
                    await box.remove()
                elif operation == "internal":
                    await box.run_internal("true", [])
                else:
                    await box.exec("true", on_data=lambda _: None)
        assert all(p.returncode is not None for p in children)
        assert box.busy == 0
    asyncio.run(scenario())


def test_failed_termination_still_kills_client(monkeypatch):
    async def scenario():
        proc = await asyncio.create_subprocess_exec("sleep", "5")
        monkeypatch.setattr(sandbox, "_docker", AsyncMock(side_effect=SandboxError("offline")))
        try:
            with pytest.raises(SandboxError, match="offline"):
                await DockerSandbox("test")._terminate(proc, "cmd")
            assert proc.returncode is not None
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
    asyncio.run(scenario())


def test_retry_after_reaper_failure_and_no_delete_during_start(manager, monkeypatch):
    async def scenario():
        gate = asyncio.Event()
        started = asyncio.Event()
        async def starting(*args, **kwargs):
            started.set()
            await gate.wait()
            return DockerSandbox("starting")
        async with manager:
            manager._check_late = True
            monkeypatch.setattr(DockerSandbox, "start", starting)
            remove = AsyncMock(side_effect=[SandboxError("offline"), None, None])
            monkeypatch.setattr(DockerSandbox, "remove", remove)
            task = asyncio.create_task(manager.start("image"))
            await started.wait()
            lifecycle.list_owned.return_value = [("starting", manager.owner_id)]
            await manager.reap_idle()
            remove.assert_not_awaited()
            gate.set()
            box = await task
            idle = DockerSandbox("idle")
            idle.last_active = 0
            manager._live.add(idle)
            with pytest.raises(SandboxError):
                await manager.reap_idle()
            assert idle in manager._live
            assert await manager.reap_idle() == [idle]
            assert box in manager._live
            lifecycle.list_owned.return_value = []
    asyncio.run(scenario())


def test_verifier_keeps_partial_output_on_infrastructure_error(tmp_path, monkeypatch):
    from projectb import tbench

    task = tbench.TaskSpec(name="t", task_dir=tmp_path, instruction="", image="img", cpus=1,
                           memory_mb=512, agent_timeout_s=30, verifier_timeout_s=30)
    box = DockerSandbox("broken")
    async def fail(command, *, on_data, timeout):
        on_data(b"batch 19\n")
        raise SandboxError("WaitPID EOF")

    monkeypatch.setattr(box, "copy_in", AsyncMock())
    monkeypatch.setattr(box, "exec", fail)
    monkeypatch.setattr(tbench, "_exec_capture", AsyncMock(return_value=(0, "")))
    with pytest.raises(SandboxError, match="WaitPID EOF"):
        asyncio.run(tbench._verify(task, box, tmp_path))
    assert "batch 19" in (tmp_path / "verifier.log").read_text()
    assert not (tmp_path / "result.json").exists()


def test_reconcile_attempts_other_orphans_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(lifecycle, "list_owned", AsyncMock(return_value=[("a","gone"), ("b","gone")]))
    remove = AsyncMock(side_effect=[SandboxError("offline"), None])
    monkeypatch.setattr(DockerSandbox, "remove", remove)
    with pytest.raises(SandboxError, match="offline"):
        asyncio.run(lifecycle.reconcile(tmp_path))
    assert remove.await_count == 2


def test_failed_delete_retried_by_timer_and_other_requests_continue(manager, monkeypatch):
    async def scenario():
        attempted = asyncio.Event()
        recovered = asyncio.Event()
        stale, live = DockerSandbox("stale"), DockerSandbox("live")
        stale.last_active = 0

        async def remove():
            if not attempted.is_set():
                attempted.set()
                raise SandboxError("daemon unavailable")
            recovered.set()

        monkeypatch.setattr(stale, "remove", remove)
        monkeypatch.setattr(live, "remove", AsyncMock())
        monkeypatch.setattr(DockerSandbox, "start", AsyncMock(return_value=live))
        manager.scan_interval_s = .01
        async with asyncio.timeout(1):
            async with manager:
                manager._live.add(stale)
                await attempted.wait()
                assert await manager.start("healthy") is live
                await recovered.wait()
                assert manager._live == {live}
                await manager.remove(live)
    asyncio.run(scenario())


def test_cancelled_delete_retains_box_until_retry(manager, monkeypatch):
    async def scenario():
        started = asyncio.Event()
        box = DockerSandbox("cancelled")

        async def stuck():
            started.set()
            await asyncio.Event().wait()

        async with manager:
            manager._live.add(box)
            monkeypatch.setattr(box, "remove", stuck)
            task = asyncio.create_task(manager.remove(box))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert box in manager._live
            monkeypatch.setattr(box, "remove", AsyncMock())
            await manager.reap_idle()
            box.remove.assert_awaited_once()
            assert not manager._live
    asyncio.run(scenario())


def test_repeated_remove_accepts_only_container_absence(monkeypatch):
    docker = AsyncMock(side_effect=[
        (1, b"", b"Error response from daemon: No such container: abc"),
        (1, b"", b"Cannot connect to the Docker daemon"),
    ])
    monkeypatch.setattr(sandbox, "_docker", docker)
    box = DockerSandbox("abc")
    asyncio.run(box.remove())
    with pytest.raises(SandboxError, match="Cannot connect"):
        asyncio.run(box.remove())
