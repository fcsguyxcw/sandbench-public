"""离线单元测试及仅限独占 Linux 机显式启用的真实 OCI 验收。"""
import asyncio
import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from projectb import oci_service as service
from projectb.sandbox import CommandTimeout, PIDS_LIMIT, SandboxError
from projectb.sandbox_sessions import IMAGE, LIMITS


def test_recovery_ignores_unowned_live_and_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr("projectb.oci._docker", AsyncMock(return_value=(0, b"", b"")))
    monkeypatch.setattr(service, "CGROUP_V2_ROOT", tmp_path / "fake")
    monkeypatch.setattr(service, "_mounts", lambda root: [])
    live, stale, unknown = [tmp_path / f"projectb-oci-{i:012x}" for i in range(3)]
    for path in (live, stale, unknown):
        path.mkdir()
    for path in (live, stale):
        (path / "owner").write_text(f"{path.name[-12:]} runc")
    (tmp_path / "projectb-oci-aaaaaaaaaaaa").symlink_to(live)
    fd = service._lock(live)
    try:
        assert asyncio.run(service._recover(tmp_path)) == ["000000000001"]
        assert live.exists() and unknown.exists() and not stale.exists()
    finally:
        os.close(fd)


def test_wrong_owner_cannot_trigger_cleanup(tmp_path):
    folder = tmp_path / "projectb-oci-123456789abc"
    folder.mkdir()
    (folder / "owner").write_text("abcdef123456 runc")
    with pytest.raises(SandboxError, match="ownership"):
        asyncio.run(service._recover(tmp_path))
    assert folder.exists()


def test_failed_cleanup_preserves_owner_and_retries(tmp_path, monkeypatch):
    monkeypatch.setattr("projectb.oci._docker", AsyncMock(return_value=(0, b"", b"")))
    monkeypatch.setattr(service, "CGROUP_V2_ROOT", tmp_path / "fake")
    monkeypatch.setattr(service, "_mounts", lambda root: [])
    folder = tmp_path / "projectb-oci-123456789abc"
    bundle = folder / "bundles" / "pb-123456789abc0000"
    bundle.mkdir(parents=True)
    (folder / "owner").write_text("123456789abc runsc")
    rollback = AsyncMock(side_effect=[False, True])
    monkeypatch.setattr(service._Bundles, "_rollback_bundle", rollback)
    with pytest.raises(SandboxError, match="incomplete"):
        asyncio.run(service._recover(tmp_path))
    assert bundle.exists() and (folder / "owner").is_file()
    assert asyncio.run(service._recover(tmp_path)) == ["123456789abc"]
    assert not folder.exists()
    assert rollback.await_args.args[-1] == "runsc"


linux = pytest.mark.skipif(os.getenv("PROJECTB_OCI_TEST") != "1", reason="requires dedicated Linux root")


@linux
@pytest.mark.parametrize("runtime", ["runc", "runsc"])
@pytest.mark.parametrize("pool", [0, 2])
def test_mcp_stdio(runtime, pool):
    from projectb.mcp_smoke import StdioServerParameters, exercise
    args = ["-m", "projectb.sandbox_mcp", "--backend", "oci", "--runtime", runtime, "--pool-size", str(pool)]
    asyncio.run(exercise(StdioServerParameters(command=sys.executable, args=args)))
    assert not list(service._ROOT.iterdir())


@linux
def test_killed_owner_is_reclaimed_without_touching_live_service():
    code = """
import asyncio, os, signal
from projectb.oci_service import OciService
from projectb.sandbox_sessions import IMAGE, LIMITS
async def crash():
    async with OciService(IMAGE, memory_mb=512) as manager:
        await manager.start(IMAGE, **LIMITS)
        print(manager.owner_id, flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
asyncio.run(crash())
"""
    async def scenario():
        async with service.OciService(IMAGE, memory_mb=512) as live:
            box = await live.start(IMAGE, **LIMITS)
            child = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, timeout=60)
            assert child.returncode == -signal.SIGKILL
            owner = child.stdout.strip()
            async with service.OciService(IMAGE, memory_mb=512) as restart:
                assert restart.orphans_removed == [owner]
                assert not (service.CGROUP_V2_ROOT / f"projectb-oci-{owner}").exists()
                assert owner not in Path("/proc/self/mountinfo").read_text()
                assert await box.run_internal("echo live", []) == (0, b"live\n")
        assert not list(service._ROOT.iterdir())
    asyncio.run(scenario())


@linux
def test_limits_timeout_cancel_and_copy(tmp_path):
    async def scenario():
        async with service.OciService(IMAGE, memory_mb=512) as manager:
            box = await manager.start(IMAGE, **LIMITS)
            group = manager.backend._parent_cgroup / box.container_id
            assert int((group / "pids.max").read_text()) == PIDS_LIMIT
            assert int((group / "memory.max").read_text()) == 512 * 1024**2
            assert (await box.run_internal("ls /sys/class/net", [])) == (0, b"lo\n")
            (tmp_path / "data").write_bytes(b"payload")
            await box.copy_in(str(tmp_path), "/tmp/check")
            assert await box.read_file("/tmp/check/data") == b"payload"
            with pytest.raises(CommandTimeout):
                await box.exec("sleep 5", on_data=lambda _: None, timeout=.2)
            task = asyncio.create_task(box.exec("touch /tmp/started; sleep 2; touch /tmp/late",
                                                 on_data=lambda _: None, timeout=10))
            async with asyncio.timeout(5):
                while (await box.run_internal("test -f /tmp/started", []))[0]:
                    await asyncio.sleep(.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(2)
            assert (await box.run_internal("test ! -e /tmp/late", []))[0] == 0
            await manager.remove(box)
            with pytest.raises(SandboxError, match="removal"):
                await box.read_file("/tmp/check/data")
    asyncio.run(scenario())


def test_runsc_unmounts_each_stacked_namespace_before_removing_state(tmp_path, monkeypatch):
    manager = service._Bundles(IMAGE, memory_mb=512, runtime="runsc", work_dir=tmp_path)
    manager._make_directory()
    try:
        manager.state_root.mkdir()
        target = manager.state_root / "null-netns"
        target.touch()
        monkeypatch.setattr("projectb.oci._docker", AsyncMock(return_value=(0, b"", b"")))
        unmount = AsyncMock()
        monkeypatch.setattr(service, "_run_cmd", unmount, raising=False)
        monkeypatch.setattr(service, "_mounts", lambda root: [(target, "nsfs")] * 2
                            if not unmount.await_count else [], raising=False)
        asyncio.run(manager.finish())
        assert unmount.await_count == 2
        unmount.assert_awaited_with("umount", str(target))
    finally:
        os.close(manager.fd)


def test_template_name_collision_never_removes_another_container(tmp_path, monkeypatch):
    from projectb import oci
    manager = oci.OciManager(IMAGE, memory_mb=512, work_dir=tmp_path)

    async def docker(*args, **kwargs):
        if args[0] == "run":
            raise SandboxError("name conflict")
        if args[0] == "ps":
            assert f"label=projectb.oci.template={manager.run_id}" in args
            return 0, b"", b""
        raise AssertionError(args)

    monkeypatch.setattr(oci, "_docker", docker)
    with pytest.raises(SandboxError, match="name conflict"):
        asyncio.run(manager._prepare_template())


def test_unexpected_file_preserves_owner_for_retry(tmp_path, monkeypatch):
    monkeypatch.setattr("projectb.oci._docker", AsyncMock(return_value=(0, b"", b"")))
    monkeypatch.setattr(service, "CGROUP_V2_ROOT", tmp_path / "fake")
    monkeypatch.setattr(service, "_mounts", lambda root: [])
    folder = tmp_path / "projectb-oci-123456789abc"
    folder.mkdir()
    marker = folder / "owner"
    marker.write_text("123456789abc runc")
    extra = folder / "unexpected"
    extra.touch()
    with pytest.raises((OSError, SandboxError)):
        asyncio.run(service._recover(tmp_path))
    assert extra.exists() and marker.is_file()
    extra.unlink()
    assert asyncio.run(service._recover(tmp_path)) == ["123456789abc"]


def test_failed_final_rmdir_restores_owner(tmp_path, monkeypatch):
    monkeypatch.setattr("projectb.oci._docker", AsyncMock(return_value=(0, b"", b"")))
    monkeypatch.setattr(service, "CGROUP_V2_ROOT", tmp_path / "fake")
    monkeypatch.setattr(service, "_mounts", lambda root: [])
    folder = tmp_path / "projectb-oci-123456789abc"
    folder.mkdir()
    marker = folder / "owner"
    marker.write_text("123456789abc runsc")
    with monkeypatch.context() as patch:
        patch.setattr(Path, "rmdir", lambda path: (path / "late").touch() or os.rmdir(path))
        with pytest.raises(OSError):
            asyncio.run(service._recover(tmp_path))
    assert marker.read_text() == "123456789abc runsc"
    assert (folder / "late").exists()


def test_recovery_rejects_nested_mount_before_bundle_removal(tmp_path, monkeypatch):
    manager = service._Bundles(IMAGE, memory_mb=512, work_dir=tmp_path)
    bundle = manager.bundles_dir / "pb-123456789abc0000"
    bundle.mkdir(parents=True)
    nested = bundle / "upper"
    nested.mkdir()
    monkeypatch.setattr(service, "_mounts", lambda root: [(nested, "tmpfs")])
    monkeypatch.setattr("projectb.oci._run_cmd", AsyncMock(return_value=(0, b"", b"")))
    with pytest.raises(SandboxError, match="Unexpected mount"):
        asyncio.run(manager.collect(set()))
    assert nested.exists()


def test_cancel_during_rollback_waits_for_cleanup(tmp_path, monkeypatch):
    async def scenario():
        manager = service._Bundles(IMAGE, memory_mb=512, work_dir=tmp_path)
        manager._template = {}
        monkeypatch.setattr("projectb.oci.sanitize_config", lambda *args, **kwargs: {})
        monkeypatch.setattr("projectb.oci._run_cmd", AsyncMock(side_effect=SandboxError("mount failed")))
        started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def rollback(*args):
            started.set()
            await release.wait()
            finished.set()
            return True

        monkeypatch.setattr(manager, "_rollback_bundle", rollback)
        task = asyncio.create_task(manager.start(IMAGE))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()

    asyncio.run(scenario())


def test_mounts_under_linked_parent(tmp_path, monkeypatch):
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    mount = tmp_path / "upper"
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: f"1 2 0:3 / {mount} rw - tmpfs tmpfs rw")
    assert service._mounts(alias) == [(mount, "tmpfs")]


def test_recovery_skips_unmarked_before_lock(tmp_path, monkeypatch):
    (tmp_path / "projectb-oci-123456789abc").mkdir()
    monkeypatch.setattr(service, "_lock", lambda path: pytest.fail("creator has not locked yet"))
    assert asyncio.run(service._recover(tmp_path)) == []


def test_collect_continues_after_failure(tmp_path, monkeypatch):
    manager = service._Bundles(IMAGE, memory_mb=512, work_dir=tmp_path)
    for i in range(2):
        (manager.bundles_dir / f"pb-{i:016x}").mkdir(parents=True)
    rollback = AsyncMock(side_effect=[False, True])
    monkeypatch.setattr(manager, "_rollback_bundle", rollback)
    with pytest.raises(SandboxError, match="incomplete"):
        asyncio.run(manager.collect(set()))
    assert rollback.await_count == 2


def test_recovery_continues_after_invalid_owner(tmp_path, monkeypatch):
    bad, good = [tmp_path / f"projectb-oci-{i:012x}" for i in range(2)]
    for folder in (bad, good):
        folder.mkdir()
        (folder / "owner").write_text("000000000001 runc")
    monkeypatch.setattr(Path, "iterdir", lambda path: iter([bad, good]))
    finish = AsyncMock()
    monkeypatch.setattr(service._Bundles, "finish", finish)
    with pytest.raises(SandboxError, match="ownership"):
        asyncio.run(service._recover(tmp_path))
    finish.assert_awaited_once()


def test_template_already_gone(tmp_path, monkeypatch):
    manager = service._Bundles(IMAGE, memory_mb=512, work_dir=tmp_path)

    async def docker(*args, check=True):
        if args[0] == "ps":
            return 0, b"abc", b""
        assert not check
        return 1, b"", b"No such container: abc"

    monkeypatch.setattr("projectb.oci._docker", docker)
    asyncio.run(manager._remove_template())


def test_lock_failure_leaves_no_empty_instance(tmp_path, monkeypatch):
    manager = service._Bundles(IMAGE, memory_mb=512, work_dir=tmp_path)

    def fail(path):
        raise BlockingIOError

    monkeypatch.setattr(service, "_lock", fail)
    with pytest.raises(BlockingIOError):
        manager._make_directory()
    assert not manager.work_dir.exists()


def test_invalid_host_does_not_create_metrics(tmp_path, monkeypatch):
    from projectb import sandbox_mcp

    metrics = tmp_path / "metrics.jsonl"
    monkeypatch.setattr(sys, "argv", ["mcp", "--backend", "oci", "--metrics", str(metrics)])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sandbox_mcp, "check_local_engine", AsyncMock())
    with pytest.raises(RuntimeError, match="Linux root"):
        asyncio.run(sandbox_mcp.main())
    assert not metrics.exists()
