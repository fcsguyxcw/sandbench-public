"""一次性预热沙箱的分组、补货与清理。"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from projectb.lifecycle import OWNER_DIR, SandboxManager, list_owned, reconcile
from projectb.pool import SandboxPool
from projectb.sandbox import DockerSandbox

from test_lifecycle import IMAGE, container_exists, needs_docker, run


class FakeManager(SandboxManager):
    def __init__(self):
        super().__init__()
        self.starts: list[tuple[DockerSandbox, dict]] = []
        self.removes: list[DockerSandbox] = []
        self.refill_gate = asyncio.Event()
        self.refill_gate.set()
        self.refill_started = asyncio.Event()
        self.starting = self.peak = self.cancelled = 0
        self.finish_on_cancel = False
        self.failures: list[str | None] = []
        self.fail_remove: DockerSandbox | None = None

    async def start(self, image: str, *, idle_exempt: bool = False, **kwargs) -> DockerSandbox:
        box = DockerSandbox(str(len(self.starts)))
        self.starts.append((box, dict(image=image, idle_exempt=idle_exempt, **kwargs)))
        if idle_exempt:
            self.starting += 1
            self.peak = max(self.peak, self.starting + len(self._idle_exempt))
            self.refill_started.set()
            failure = self.failures.pop(0) if self.failures else None
            try:
                await self.refill_gate.wait()
                if failure is not None:
                    raise ValueError(failure)
            except asyncio.CancelledError:
                self.cancelled += 1
                if not self.finish_on_cancel:
                    raise
            finally:
                self.starting -= 1
            box.last_active = 0
            self._idle_exempt.add(box)
        self._live.add(box)
        return box

    async def remove(self, box: DockerSandbox) -> None:
        await asyncio.sleep(0)
        self.removes.append(box)
        if box is self.fail_remove:
            raise ValueError("remove failed")
        self._live.remove(box)
        self._idle_exempt.discard(box)


def test_groups_include_image_and_all_resource_limits() -> None:
    async def scenario() -> None:
        manager = FakeManager()
        base = dict(image="first", cpuset=[0], memory_mb=128, platform="linux/amd64", runtime="runc")
        keys = [
            base, {**base, "image": "second"}, {**base, "cpuset": [1]}, {**base, "memory_mb": 256},
            {**base, "platform": "linux/arm64"}, {**base, "runtime": "runsc"},
        ]
        async with SandboxPool(manager, 1) as pool:
            for key in keys:
                await pool.warm(**key)
            for (expected, kwargs), key in zip(manager.starts[:len(keys)], keys):
                assert kwargs == {**key, "idle_exempt": True}
                box, hit = await pool.acquire(**{**key, "cpuset": tuple(key["cpuset"])})
                assert box is expected and hit
                await manager.remove(box)
            assert pool.take_stats()["hits"] == len(keys)
        assert not manager._live

    asyncio.run(scenario())


def test_concurrent_hits_refill_to_capacity_and_empty_pool_starts_cold() -> None:
    async def scenario() -> None:
        manager = FakeManager()
        async with SandboxPool(manager, 2) as pool:
            await asyncio.gather(pool.warm("img"), pool.warm("img"))
            assert len(manager.starts) == manager.peak == 2
            manager.refill_gate.clear()
            manager.refill_started.clear()
            before = time.monotonic()
            acquired = await asyncio.gather(pool.acquire("img"), pool.acquire("img"))
            assert all(hit for _, hit in acquired)
            used = {box for box, _ in acquired}
            assert len(used) == 2
            assert all(box not in manager._idle_exempt and box.last_active >= before for box in used)
            await asyncio.wait_for(manager.refill_started.wait(), 1)
            cold, hit = await asyncio.wait_for(pool.acquire("img"), 1)
            assert not hit and cold not in used and cold not in manager._idle_exempt
            assert manager.starting == manager.peak == 2
            assert len(manager.starts) == 5
            manager.refill_gate.set()
            await pool.wait_refills()
            for box in used | {cold}:
                await manager.remove(box)
            fresh, hit = await pool.acquire("img")
            assert hit and fresh not in used | {cold}
            await manager.remove(fresh)
            await pool.wait_refills()
            stats = pool.take_stats()
            assert (stats["hits"], stats["misses"], stats["refill_errors"]) == (3, 1, 0)
            assert len(stats["refill_seconds"]) == 5
            assert all(seconds >= 0 for seconds in stats["refill_seconds"])
            assert pool.take_stats() == {
                "hits": 0, "misses": 0, "refill_errors": 0, "refill_error_examples": [], "refill_seconds": [],
            }
        assert not manager._live

    asyncio.run(scenario())


def test_initial_fill_failure_retracts_successful_siblings() -> None:
    async def scenario() -> None:
        manager = FakeManager()
        manager.failures = [None, "boom", None]
        async with SandboxPool(manager, 3) as pool:
            with pytest.raises(ValueError, match="boom"):
                await pool.warm("img")
            assert len(manager.removes) == 2
            assert not manager._live
            await pool.warm("img")
            assert len(manager._idle_exempt) == 3
        assert not manager._live

    asyncio.run(scenario())


def test_failed_background_refills_are_counted_and_next_acquire_can_recover(capsys: pytest.CaptureFixture) -> None:
    async def scenario() -> None:
        manager = FakeManager()
        async with SandboxPool(manager, 5) as pool:
            manager.failures = ["one", "one", "two", "three", "four"]
            cold, hit = await pool.acquire("img")
            assert not hit
            await pool.wait_refills()
            stats = pool.take_stats()
            assert stats["refill_errors"] == 5
            assert stats["refill_error_examples"] == ["ValueError: one", "ValueError: two", "ValueError: three"]
            assert stats["refill_seconds"] == []
            assert len(manager.starts) == 6 and manager._live == {cold}
            await manager.remove(cold)
            cold, hit = await pool.acquire("img")
            assert not hit
            await manager.remove(cold)
            await pool.wait_refills()
            fresh, hit = await pool.acquire("img")
            assert hit
            await manager.remove(fresh)
        assert not manager._live

    asyncio.run(scenario())
    assert capsys.readouterr().err.count("pool refill failed") == 5


@pytest.mark.parametrize("finish_on_cancel", [False, True])
def test_close_cancels_stalled_refills_after_timeout_and_removes_any_returned_box(finish_on_cancel: bool) -> None:
    async def scenario() -> None:
        manager = FakeManager()
        with pytest.raises(ValueError, match="pool size"):
            SandboxPool(manager, 0)
        with pytest.raises(ValueError, match="close timeout"):
            SandboxPool(manager, 2, close_timeout_s=-1)
        pool = SandboxPool(manager, 2, close_timeout_s=0.05)
        await pool.warm("first")
        await pool.warm("second")
        manager.refill_gate.clear()
        manager.refill_started.clear()
        manager.finish_on_cancel = finish_on_cancel
        box, hit = await pool.acquire("first")
        assert hit
        await manager.refill_started.wait()
        before_close = time.monotonic()
        await asyncio.wait_for(asyncio.gather(pool.aclose(), pool.aclose()), 1)
        assert time.monotonic() - before_close >= 0.04
        assert manager.cancelled == 1
        assert len(manager.removes) == (4 if finish_on_cancel else 3)
        assert manager._live == {box} and not manager._idle_exempt
        await manager.remove(box)
        with pytest.raises(RuntimeError, match="closed"):
            await pool.warm("first")
        with pytest.raises(RuntimeError, match="closed"):
            await pool.acquire("first")

    asyncio.run(scenario())


def test_close_keeps_deleting_after_a_remove_failure() -> None:
    async def scenario() -> None:
        manager = FakeManager()
        pool = SandboxPool(manager, 2)
        await pool.warm("first")
        await pool.warm("second")
        failed = manager.starts[0][0]
        manager.fail_remove = failed
        for _ in range(2):
            with pytest.raises(ValueError, match="remove failed"):
                await pool.aclose()
        assert len(manager.removes) == 4
        assert manager._live == {failed}

    asyncio.run(scenario())


def test_close_waits_for_docker_to_return_the_id_of_a_container_already_created(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        created, return_id = asyncio.Event(), asyncio.Event()
        removed = []
        box = DockerSandbox("cid")

        async def start(cls, image, **kwargs):
            created.set()  # dockerd 已建好，客户端还没把 id 交给 manager。
            await return_id.wait()
            return box

        async def remove(self):
            removed.append(self)

        monkeypatch.setattr(DockerSandbox, "start", classmethod(start))
        monkeypatch.setattr(DockerSandbox, "remove", remove)
        manager = SandboxManager()
        manager._lock_fd = os.open(os.devnull, os.O_RDONLY)
        try:
            pool = SandboxPool(manager, 1)
            warming = asyncio.create_task(pool.warm("img"))
            await created.wait()
            closing = asyncio.create_task(pool.aclose())
            for _ in range(3):
                await asyncio.sleep(0)
            assert not closing.done()
            assert box not in removed
            return_id.set()
            await closing
            with pytest.raises(RuntimeError, match="closed"):
                await warming
            assert removed == [box]
            assert not manager._live and not manager._idle_exempt
        finally:
            os.close(manager._lock_fd)

    asyncio.run(scenario())


@pytest.mark.docker
@needs_docker
def test_warmed_containers_are_independent_and_only_idle_borrowers_are_reaped() -> None:
    async def scenario() -> None:
        async with SandboxManager(idle_timeout_s=60, scan_interval_s=3600) as manager:
            async with SandboxPool(manager, 2) as pool:
                await pool.warm(IMAGE)
                for box in manager._idle_exempt:
                    box.last_active = time.monotonic() - 61
                assert await manager.reap_idle() == []
                first, hit = await pool.acquire(IMAGE)
                assert hit and first.last_active > time.monotonic() - 60
                assert await run(first, "touch /tmp/pool-test") == (0, "")
                second, hit = await pool.acquire(IMAGE)
                assert hit and first.container_id != second.container_id
                assert await run(second, "test ! -e /tmp/pool-test") == (0, "")
                first.last_active = time.monotonic() - 61
                assert await manager.reap_idle() == [first]
                assert not container_exists(first.container_id)
                await manager.remove(second)
                await pool.wait_refills()

    asyncio.run(scenario())


@pytest.mark.docker
@needs_docker
def test_reconcile_removes_all_warm_containers_after_sigkill() -> None:
    script = textwrap.dedent(
        f"""
        import asyncio, os, signal
        from projectb.lifecycle import SandboxManager
        from projectb.pool import SandboxPool

        async def main():
            async with SandboxManager() as manager:
                async with SandboxPool(manager, 2) as pool:
                    await pool.warm({IMAGE!r})
                    print(manager.owner_id, flush=True)
                    os.kill(os.getpid(), signal.SIGKILL)

        asyncio.run(main())
        """
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert proc.returncode == -signal.SIGKILL, proc.stderr

    async def scenario() -> None:
        owner = proc.stdout.strip()
        orphans = {cid for cid, who in await list_owned() if who == owner}
        assert len(orphans) == 2
        assert orphans <= set(await reconcile(OWNER_DIR))
        assert all(not container_exists(cid) for cid in orphans)

    asyncio.run(scenario())
