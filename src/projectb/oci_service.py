"""MCP 专用 OCI 归属。目录锁覆盖模板准备到最后一次卸载，压测目录不参与对账。"""
from __future__ import annotations

import asyncio
import fcntl
import os
import re
import shutil
import stat
import sys
from pathlib import Path

from .lifecycle import ManagedSandboxes, _log
from .oci import CGROUP_V2_ROOT, OciManager, OciSandbox, _run_cmd, _unescape_mountinfo, _wait_cleanup, extract_state_cids
from .sandbox import SandboxError

_ROOT = Path("/var/lib/projectb/oci")


def _mounts(root: Path) -> list[tuple[Path, str]]:
    root = root.resolve()
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text(errors="replace").splitlines():
        fields, fs = line.split(" - ", 1)
        path = Path(_unescape_mountinfo(fields.split()[4]))
        if path.is_relative_to(root):
            mounts.append((path, fs.split()[0]))
    return mounts


def _lock(path: Path) -> int:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


class _Bundles(OciManager):
    fd: int | None = None

    def _make_directory(self):
        super()._make_directory()
        marker = self.work_dir / "owner"
        try:
            self.fd = _lock(self.work_dir)
            marker.write_text(f"{self.run_id} {self.runtime}")
        except OSError:
            try:
                if self.fd is not None:
                    marker.unlink(missing_ok=True)
                self.work_dir.rmdir()
            finally:
                if self.fd is not None:
                    os.close(self.fd)
                    self.fd = None
            raise

    async def _prepare_template(self):
        if self._parent_cgroup is None or not {"pids", "memory"} <= set(
            (self._parent_cgroup / "cgroup.subtree_control").read_text().split()
        ):
            raise SandboxError("OCI MCP requires cgroup v2 memory and pids controllers")
        await super()._prepare_template()

    async def _rollback_bundle(self, cid: str, bundle_dir: Path, runtime: str) -> bool:
        rootfs = bundle_dir / "rootfs"
        if rootfs.is_symlink():
            raise SandboxError(f"Unexpected link: {rootfs}")
        mounts = _mounts(bundle_dir)
        if mounts and mounts != [(rootfs.resolve(), "overlay")]:
            raise SandboxError(f"Unexpected mount in OCI bundle: {mounts}")
        async with asyncio.timeout(30):
            return await super()._rollback_bundle(cid, bundle_dir, runtime)

    async def collect(self, known: set[str]) -> None:
        ids = extract_state_cids(self.state_root, self.bundles_dir)
        errors = []
        for cid in sorted(ids - known):
            try:
                bundle = self.bundles_dir / cid
                if not re.fullmatch(r"pb-[0-9a-f]{16}", cid) or bundle.is_symlink():
                    raise SandboxError(f"Unexpected OCI bundle: {cid!r}")
                if not await self._rollback_bundle(cid, bundle, self.runtime):
                    raise SandboxError(f"OCI cleanup incomplete: {cid}")
            except Exception as error:
                _log(f"cannot reclaim {cid}: {error}")
                errors.append(error)
        if errors:
            raise errors[0]

    async def _failed_setup(self):
        await self.finish()

    async def finish(self):
        await self.collect(set())
        if self._parent_cgroup and self._parent_cgroup.exists():
            self._parent_cgroup.rmdir()
        await self._remove_template()
        # 并发 runsc create 可能在同一路径叠挂多个空网络命名空间。
        mounts = _mounts(self.work_dir)
        for path, fs in mounts:
            if self.runtime != "runsc" or fs != "nsfs" or path != (self.state_root / "null-netns").resolve():
                raise SandboxError(f"Unexpected mount in OCI directory: {path}")
        for path, _ in mounts:
            async with asyncio.timeout(30):
                await _run_cmd("umount", str(path))
        if mounts and _mounts(self.work_dir):
            raise SandboxError(f"Mounts remain under {self.work_dir}")
        for path in (self.state_root, self.bundles_dir, self.lower_dir):
            if path.exists():
                await _wait_cleanup(asyncio.to_thread(shutil.rmtree, path))
        marker = self.work_dir / "owner"
        for entry in self.work_dir.iterdir():
            if entry != marker:
                raise SandboxError(f"Unexpected entry in OCI directory: {entry}")
        marker.unlink()
        try:
            self.work_dir.rmdir()
        except OSError:
            # 检查后仍可能出现新文件，保留归属供下次启动重试。
            with marker.open("x") as file:
                file.write(f"{self.run_id} {self.runtime}")
            raise


async def _recover(root: Path) -> list[str]:
    removed = []
    errors = []
    for path in root.iterdir():
        match = re.fullmatch(r"projectb-oci-([0-9a-f]{12})", path.name)
        if not match or path.is_symlink() or not path.is_dir():
            continue
        # 创建者先锁目录再写标记。不要抢占刚 mkdir 的实例，拿锁后再核验一次。
        marker = path / "owner"
        if not marker.is_file() or marker.is_symlink():
            continue
        try:
            fd = _lock(path)
        except (FileNotFoundError, BlockingIOError):
            continue
        except OSError as error:
            _log(f"cannot lock {path}: {error}")
            errors.append(error)
            continue
        try:
            if not marker.is_file() or marker.is_symlink():
                continue
            owner = match[1]
            text = marker.read_text()
            if text not in (f"{owner} runc", f"{owner} runsc"):
                raise SandboxError(f"Invalid OCI ownership: {path}")
            old = _Bundles("", memory_mb=0, runtime=text.split()[1], work_dir=root)
            old._set_paths(owner)
            if any(p.is_symlink() for p in (old.state_root, old.bundles_dir, old.lower_dir)):
                raise SandboxError(f"Unexpected link in {path}")
            old._parent_cgroup = CGROUP_V2_ROOT / path.name
            await old.finish()
            removed.append(owner)
            _log(f"removed orphan OCI instance {owner}")
        except Exception as error:
            _log(f"cannot reclaim {path}: {error}")
            errors.append(error)
        finally:
            os.close(fd)
    if errors:
        raise errors[0]
    return removed


class OciService(ManagedSandboxes):
    def __init__(self, image: str, *, memory_mb: int, runtime: str = "runc"):
        if runtime not in ("runc", "runsc"):
            raise ValueError("Unsupported OCI runtime")
        if sys.platform != "linux" or os.geteuid() != 0:
            raise RuntimeError("Direct OCI MCP requires Linux root")
        super().__init__(idle_timeout_s=float("inf"))
        self.backend = _Bundles(image, memory_mb=memory_mb, runtime=runtime, work_dir=_ROOT)
        self.owner_id = self.backend.run_id

    async def __aenter__(self):
        for path in (_ROOT.parent, _ROOT):
            path.mkdir(mode=0o700, exist_ok=True)
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid or info.st_mode & 0o077:
                raise SandboxError(f"Expected private root directory: {path}")
        self.orphans_removed = await _recover(_ROOT)
        try:
            await self.backend.__aenter__()
        except BaseException:
            if self.backend.fd is not None:
                os.close(self.backend.fd)
            raise
        self._lock_fd = self.backend.fd
        self._reaper = asyncio.create_task(self._reap_loop())
        return self

    async def _create(self, image, *, cpuset=None, platform=None, runtime=None, network=None, **kwargs):
        if cpuset is not None or platform is not None or runtime not in (None, self.backend.runtime) or network != "none":
            raise ValueError("OCI MCP supports only its configured offline template")
        async with asyncio.timeout(30):
            return await self.backend.start(image, network=network, **kwargs)

    async def _delete(self, box: OciSandbox):
        if not await self.backend._rollback_bundle(box.container_id, box.bundle_dir, box.runtime):
            raise SandboxError(f"Cannot remove OCI sandbox {box.container_id}")
        self.backend._live.discard(box)

    async def _late(self, errors):
        if not self._creating:
            try:
                await self.backend.collect({box.container_id for box in self._live})
            except Exception as error:
                errors.append(error)

    async def _finish(self):
        try:
            await self.backend.finish()
        finally:
            os.close(self._lock_fd)
            self._lock_fd = None
