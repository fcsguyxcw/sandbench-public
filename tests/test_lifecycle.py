"""沙箱生命周期（lifecycle.py）和容器资源限制（sandbox.py）：内部实验记录 第 4 步。

隔离效果（宿主机、元数据、容器互访）只能在装了 iptables 规则的 Linux 云主机上验证，见 docs/CLOUD.md；这里不测。
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pytest

from projectb.lifecycle import OWNER_LABEL, SandboxManager, owner_alive
from projectb.sandbox import PIDS_LIMIT, DockerSandbox, SandboxError

IMAGE = "ubuntu:24.04"


def test_owner_is_alive_while_its_lock_is_held(tmp_path: Path) -> None:
    fd = os.open(tmp_path / "me.lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert owner_alive("me", tmp_path)
    os.close(fd)  # 进程死了，内核释放锁也是这样
    assert not owner_alive("me", tmp_path)
    assert not (tmp_path / "me.lock").exists()  # 死主人的锁文件顺手删掉
    assert not owner_alive("never-existed", tmp_path)


# ---- 需要 Docker ----


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


needs_docker = pytest.mark.skipif(not docker_available(), reason="docker not available")


def container_exists(container_id: str) -> bool:
    return subprocess.run(["docker", "inspect", container_id], capture_output=True).returncode == 0


async def run(box: DockerSandbox, command: str) -> tuple[int, str]:
    chunks: list[bytes] = []
    result = await box.exec(command, on_data=chunks.append, timeout=60)
    return result.exit_code, b"".join(chunks).decode(errors="replace")


@pytest.mark.docker
@needs_docker
def test_restart_removes_containers_of_a_killed_run_but_not_of_a_live_one() -> None:
    # 一个 harness 进程起了容器后被 kill -9：finally 没机会跑，容器成了孤儿。
    script = textwrap.dedent(
        f"""
        import asyncio, os, signal
        from projectb.lifecycle import SandboxManager

        async def main():
            async with SandboxManager() as sandboxes:
                box = await sandboxes.start({IMAGE!r})
                print(box.container_id, flush=True)
                os.kill(os.getpid(), signal.SIGKILL)

        asyncio.run(main())
        """
    )

    async def scenario() -> None:
        async with SandboxManager() as other:  # 另一个还活着的 harness，它的容器不能被当成孤儿
            live = await other.start(IMAGE)
            proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
            assert proc.returncode == -signal.SIGKILL, proc.stderr
            orphan = proc.stdout.strip()
            assert container_exists(orphan)
            async with SandboxManager() as restarted:
                assert [c[:12] for c in restarted.orphans_removed] == [orphan[:12]]
                assert not container_exists(orphan)
                assert container_exists(live.container_id)
            await other.remove(live)

    asyncio.run(scenario())


@pytest.mark.docker
@needs_docker
def test_container_without_a_lock_file_is_an_orphan() -> None:
    # 宿主机重启后锁文件还在，但没人持有；锁文件被清掉的情况也一样算死
    ghost = uuid.uuid4().hex
    container_id = subprocess.run(
        ["docker", "run", "-d", "--label", f"{OWNER_LABEL}={ghost}", "--entrypoint", "sleep", IMAGE, "infinity"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    async def scenario() -> list[str]:
        async with SandboxManager() as sandboxes:
            return sandboxes.orphans_removed

    removed = asyncio.run(scenario())
    assert [r[:12] for r in removed] == [container_id[:12]]
    assert not container_exists(container_id)


@pytest.mark.docker
@needs_docker
def test_idle_sandbox_is_reclaimed_and_later_calls_fail_loudly() -> None:
    async def scenario() -> None:
        async with SandboxManager(idle_timeout_s=1.0, scan_interval_s=3600) as sandboxes:
            idle = await sandboxes.start(IMAGE)
            busy = await sandboxes.start(IMAGE)
            long_command = asyncio.create_task(run(busy, "sleep 3"))  # 跑着长命令的不算空闲
            await asyncio.sleep(1.5)
            reaped = await sandboxes.reap_idle()
            assert reaped == [idle]
            assert not container_exists(idle.container_id)
            with pytest.raises(SandboxError, match="reclaimed after .* idle"):
                await run(idle, "true")
            assert await long_command == (0, "")
            await sandboxes.remove(idle)  # 已回收的再删不报错
            await sandboxes.remove(busy)

    asyncio.run(scenario())


@pytest.mark.docker
@needs_docker
def test_pids_and_swap_limits() -> None:
    async def scenario() -> None:
        async with SandboxManager() as sandboxes:
            box = await sandboxes.start(IMAGE, memory_mb=256)
            try:
                assert await run(box, "cat /sys/fs/cgroup/pids.max") == (0, f"{PIDS_LIMIT}\n")
                # cgroup v2 的 memory.swap.max 是除内存以外还能用的 swap；--memory-swap 等于 --memory 时为 0
                assert await run(box, "cat /sys/fs/cgroup/memory.swap.max") == (0, "0\n")
                # 真正的 fork 炸弹在云主机上验证（docs/CLOUD.md）：本机 amd64 镜像靠仿真，起几千个进程要几分钟。
                # 内存炸弹：tail 读没有换行的输入时把整行留在内存里，超过 256MB 被 OOM 杀掉（137）
                rc, out = await run(box, "head -c 1G /dev/zero | tail -n 1 > /dev/null; echo ${PIPESTATUS[1]}")
                assert out.endswith("Killed                  | tail -n 1 > /dev/null\n137\n"), out
                assert await run(box, "echo alive") == (0, "alive\n")
            finally:
                await sandboxes.remove(box)

    asyncio.run(scenario())


@pytest.mark.docker
@needs_docker
def test_late_docker_container_is_collected_without_touching_healthy_one(monkeypatch):
    # daemon 接单后先断开客户端，等另一个任务已成功才让旧请求在 Docker 上落地。
    async def scenario():
        original = DockerSandbox.start
        release = asyncio.Event()
        pending = []

        async def delayed(image, **kwargs):
            async def daemon():
                await release.wait()
                return await original(image, **kwargs)

            pending.append(asyncio.create_task(daemon()))
            raise SandboxError("docker run timed out")

        async with SandboxManager() as manager:
            with monkeypatch.context() as patch:
                patch.setattr(DockerSandbox, "start", delayed)
                with pytest.raises(SandboxError, match="timed out"):
                    await manager.start(IMAGE)
            healthy = await manager.start(IMAGE)
            await manager.reap_idle()
            release.set()
            late = await pending[0]
            assert container_exists(late.container_id)
            await manager.reap_idle()
            assert not container_exists(late.container_id)
            assert await run(healthy, "echo alive") == (0, "alive\n")
            await manager.remove(healthy)
            assert not container_exists(healthy.container_id)

    asyncio.run(scenario())
