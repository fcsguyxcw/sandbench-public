"""沙箱的生命周期：归属、对账、空闲回收（内部实验记录 第 4 步）。

harness 不是常驻服务：每次 `run`（含续跑）是一个进程，进程重启就是“服务重启”（用户 2026-12-08 定）。
所有容器都经 `SandboxManager.start` 创建；正常结束时调用方自己删（tbench.run_task 的 finally）。
这里管的是正常路径走不到的情况：进程被 `kill -9`、云主机断电、某道题的协程卡住不再调用沙箱。

## 记录在哪：容器自己的 label

每个容器创建时打上 `projectb.owner=<主人 id>`，不另建数据库。记录和容器同生同灭，不会出现“记录写了、容器没起来”
或“容器起了、记录没写进去”的不一致；`docker ps --filter label=...` 就是全部记录。
题目一级的记录是批次目录里的 result.json（没有它的题续跑时重跑），和这里分开。

## 主人是否活着：flock

每个 harness 进程开一个主人 id，在 OWNER_DIR 下建 `<id>.lock` 并一直持有它的 flock。进程怎么死的都一样，
内核会释放锁；所以别的进程能拿到这把锁 = 主人已死。不用 pid 判断：pid 会被复用，而且 Mac 上 docker 跑在虚拟机里，
容器所在的系统看不到 harness 的进程。
同一台机器上同时跑两个 harness（例如两个批次）互不干扰：各自只把主人已死的容器当孤儿。

## 对账：启动时清孤儿

`SandboxManager` 进入时列出所有带 owner label 的容器，主人已死的（含锁文件不存在的）删掉，逐个打印。
宿主机重启后容器处于停止状态，`docker ps -a` 一样列得出来。

## 空闲回收

运行中每隔 SCAN_INTERVAL_S 扫一遍自己的沙箱：没有调用在进行、且最后一次调用结束已超过 IDLE_TIMEOUT_S 的，删掉并打印。
之后对它的调用抛 SandboxError，写明被回收的原因（fail loud）。
在批处理里这是兜底：每道题本来就有整题超时，正常运行时不会触发。它真正的用处在第 9 步的 MCP server：
客户端随时可能断开不回来，沙箱没有自然的结束点。

`--keep-container`（tbench 单题调试）要留下的容器不打 owner label，不归任何人管，由用户自己删。
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import sys
import time
import uuid
from pathlib import Path
from types import TracebackType

from .sandbox import DockerSandbox, ProcessSandbox, _docker

OWNER_LABEL = "projectb.owner"
OWNER_DIR = Path.home() / ".cache" / "projectb" / "owners"

# 必须长于正常运行时两次沙箱调用之间最长的间隔：一次模型请求最多 600 秒（llm.py 的 request_timeout_s），
# 会话层最多重试 3 次，退避共 14 秒（session.py），合计约 40 分钟。
IDLE_TIMEOUT_S = 45 * 60
SCAN_INTERVAL_S = 60.0


def _log(message: str) -> None:
    print(f"[sandbox] {message}", file=sys.stderr, flush=True)


def owner_alive(owner: str, owner_dir: Path) -> bool:
    if not owner or "/" in owner:
        raise ValueError(f"invalid sandbox owner: {owner!r}")
    path = owner_dir / f"{owner}.lock"
    try:
        fd = os.open(path, os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)  # 拿到了锁的话，关掉 fd 就释放了
    path.unlink(missing_ok=True)  # 主人已死，锁文件没用了
    return False


async def list_owned() -> list[tuple[str, str]]:
    """所有带 owner label 的容器（含已停止的），返回 (容器 id, 主人 id)。"""
    _, stdout, _ = await _docker(
        "ps", "-a", "--no-trunc", "--filter", f"label={OWNER_LABEL}", "--format", f'{{{{.ID}}}} {{{{.Label "{OWNER_LABEL}"}}}}'
    )
    out = []
    for line in stdout.decode().splitlines():
        container_id, owner = line.split(" ", 1)
        out.append((container_id, owner))
    return out


async def reconcile(owner_dir: Path, *, me: str | None = None) -> list[str]:
    """删掉主人已死的容器，返回它们的 id。"""
    removed = []
    errors = []
    for container_id, owner in await list_owned():
        if owner == me or owner_alive(owner, owner_dir):
            continue
        try:
            await DockerSandbox(container_id).remove()
        except Exception as error:
            _log(f"cannot remove orphan {container_id} of {owner}: {error}")
            errors.append(error)
            continue
        _log(f"removed orphan container {container_id} (owner {owner} is gone)")
        removed.append(container_id)
    if errors:
        raise errors[0]
    return removed


class ManagedSandboxes:
    def __init__(
        self,
        *,
        owner_dir: Path = OWNER_DIR,
        idle_timeout_s: float = IDLE_TIMEOUT_S,
        scan_interval_s: float = SCAN_INTERVAL_S,
    ):
        self.owner_dir = owner_dir
        self.idle_timeout_s = idle_timeout_s
        self.scan_interval_s = scan_interval_s
        self.owner_id = uuid.uuid4().hex
        self.orphans_removed: list[str] = []
        self._live: set[ProcessSandbox] = set()
        self._idle_exempt: set[ProcessSandbox] = set()
        self._removing: dict[ProcessSandbox, asyncio.Lock] = {}
        self._creating = 0
        self._check_late = False
        self._lock_fd: int | None = None
        self._reaper: asyncio.Task[None] | None = None

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        try:
            if self._reaper:
                self._reaper.cancel()
                await asyncio.gather(self._reaper, return_exceptions=True)
            try:
                await self._sweep(closing=True)
            except Exception as error:
                if exc is None:
                    raise
                exc.add_note(f"sandbox cleanup failed: {error}")
        finally:
            await self._finish()

    async def _finish(self) -> None:
        raise NotImplementedError

    async def _late(self, errors: list[Exception]) -> None:
        raise NotImplementedError

    async def _create(self, image: str, **kwargs) -> ProcessSandbox:
        raise NotImplementedError

    async def _delete(self, box: ProcessSandbox) -> None:
        await box.remove()

    async def start(self, image: str, *, keep: bool = False, idle_exempt: bool = False, **kwargs) -> ProcessSandbox:
        if self._lock_fd is None:
            raise RuntimeError("ManagedSandboxes.start called outside `async with`")
        if keep:
            return await self._keep(image, **kwargs)
        self._creating += 1
        try:
            box = await self._create(image, **kwargs)
        except BaseException:
            # 取消、超时和 CLI 报错都可能发生在 daemon 受理之后。一次空扫描不能证明不会迟到。
            self._check_late = True
            raise
        finally:
            self._creating -= 1
        if idle_exempt:
            self._idle_exempt.add(box)
        self._live.add(box)
        return box

    async def _keep(self, image: str, **kwargs) -> ProcessSandbox:
        raise ValueError("This backend does not support keep")

    def release_idle_exempt(self, box: ProcessSandbox) -> None:
        """池里的待命时间不计入空闲，从借出时重新计时。"""
        self._idle_exempt.discard(box)
        box.last_active = time.monotonic()

    async def remove(self, box: ProcessSandbox) -> None:
        if box not in self._live:
            return
        # 首次 await 前关闭入口。并发 remove 等待同一个容器，失败后下一位可以重试。
        box.reclaimed = box.reclaimed or "removal requested"
        async with self._removing.setdefault(box, asyncio.Lock()):
            if box not in self._live:
                return
            try:
                await self._delete(box)
            except BaseException as error:
                _log(f"remove {box.container_id} failed: {type(error).__name__}: {error}")
                raise
            self._live.remove(box)
            self._idle_exempt.discard(box)
            self._removing.pop(box)

    async def reap_idle(self) -> list[ProcessSandbox]:
        return await self._sweep(closing=False)

    async def _sweep(self, *, closing: bool) -> list[ProcessSandbox]:
        reaped = []
        errors = []
        for box in list(self._live):
            if box not in self._live:
                continue
            if not closing and not box.reclaimed:
                idle = time.monotonic() - box.last_active
                if box in self._idle_exempt or box.busy or idle < self.idle_timeout_s:
                    continue
                box.reclaimed = f"reclaimed after {idle:.0f}s idle (limit {self.idle_timeout_s:.0f}s)"
            try:
                await self.remove(box)
            except Exception as error:
                errors.append(error)
            else:
                _log(f"container {box.container_id[:12]} {box.reclaimed}")
                reaped.append(box)

        if self._check_late:
            await self._late(errors)
        if errors:
            for error in errors:
                _log(f"cleanup failed for owner {self.owner_id}: {error}")
            raise errors[0]
        return reaped

    async def _reap_loop(self) -> None:
        while True:
            await asyncio.sleep(self.scan_interval_s)
            try:
                await self.reap_idle()
            except Exception as error:
                _log(f"cleanup will retry on next scan: {error}")


class SandboxManager(ManagedSandboxes):
    async def __aenter__(self) -> SandboxManager:
        self.owner_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.owner_dir / f"{self.owner_id}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(fd)
            raise
        self._lock_fd = fd
        try:
            self.orphans_removed = await reconcile(self.owner_dir, me=self.owner_id)
        except BaseException:
            self._unlock()
            raise
        self._reaper = asyncio.create_task(self._reap_loop())
        return self

    def _unlock(self) -> None:
        assert self._lock_fd is not None
        try:
            (self.owner_dir / f"{self.owner_id}.lock").unlink(missing_ok=True)
        finally:
            os.close(self._lock_fd)
            self._lock_fd = None

    async def _finish(self) -> None:
        self._unlock()

    async def _create(self, image: str, **kwargs) -> DockerSandbox:
        return await DockerSandbox.start(image, labels={OWNER_LABEL: self.owner_id}, **kwargs)

    async def _keep(self, image: str, **kwargs) -> DockerSandbox:
        return await DockerSandbox.start(image, **kwargs)

    async def _late(self, errors: list[Exception]) -> None:
        try:
            owned = await list_owned()
            # ps 可能早于 run 返回 ID。拿到快照后仍有在途创建时，留到下轮再判断。
            if not self._creating:
                known = {box.container_id for box in self._live}
                for cid, owner in owned:
                    if owner == self.owner_id and cid not in known:
                        try:
                            await DockerSandbox(cid).remove()
                            _log(f"removed late container {cid}")
                        except Exception as error:
                            errors.append(error)
        except Exception as error:
            errors.append(error)
