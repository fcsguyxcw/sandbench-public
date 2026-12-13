"""按镜像和资源限制预热一次性沙箱（内部实验记录 第 6 步）。"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from types import TracebackType
from typing import Iterable

from .lifecycle import ManagedSandboxes, _log
from .sandbox import ProcessSandbox


@dataclass(frozen=True)
class PoolKey:
    image: str
    cpuset: tuple[int, ...] | None
    memory_mb: int | None
    platform: str | None
    runtime: str | None
    network: str | None = None


_Refill = asyncio.Task[ProcessSandbox | Exception]


@dataclass
class _Group:
    ready: deque[ProcessSandbox] = field(default_factory=deque)
    refills: set[_Refill] = field(default_factory=set)
    warm_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SandboxPool:
    def __init__(self, sandboxes: ManagedSandboxes, size: int, close_timeout_s: float = 30.0):
        if size < 1:
            raise ValueError("pool size must be at least 1")
        if close_timeout_s < 0:
            raise ValueError("pool close timeout must be nonnegative")
        self.sandboxes = sandboxes
        self.size = size
        self.close_timeout_s = close_timeout_s
        self._groups: dict[PoolKey, _Group] = {}
        self._closing: asyncio.Task[None] | None = None
        self._hits = self._misses = self._refill_errors = 0
        self._refill_error_examples: list[str] = []
        self._refill_seconds: list[float] = []

    async def __aenter__(self) -> SandboxPool:
        self._check_open()
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()

    def _check_open(self) -> None:
        if self._closing is not None:
            raise RuntimeError("sandbox pool is closed")

    def _group(self, key: PoolKey) -> _Group:
        if key not in self._groups:
            self._groups[key] = _Group()
        return self._groups[key]

    async def _start(self, key: PoolKey, *, idle_exempt: bool) -> ProcessSandbox:
        extra = {"network": key.network} if key.network is not None else {}
        return await self.sandboxes.start(
            key.image,
            cpuset=list(key.cpuset) if key.cpuset is not None else None,
            memory_mb=key.memory_mb,
            platform=key.platform,
            runtime=key.runtime,
            idle_exempt=idle_exempt,
            **extra,
        )

    async def warm(
        self,
        image: str,
        *,
        cpuset: list[int] | tuple[int, ...] | None = None,
        memory_mb: int | None = None,
        platform: str | None = None,
        runtime: str | None = None,
        network: str | None = None,
    ) -> None:
        """等已有补货结束，再并发补满一组。失败时撤回这次补进的待命容器。"""
        self._check_open()
        key = PoolKey(image, tuple(cpuset) if cpuset is not None else None, memory_mb, platform, runtime, network)
        group = self._group(key)
        async with group.warm_lock:
            await self._wait(group.refills)
            self._check_open()
            results = await self._wait(self._fill(key, group))
            self._check_open()
            error = next((r for r in results if isinstance(r, BaseException)), None)
            if error is not None:
                added = [box for box in group.ready if box in results]
                for box in added:
                    group.ready.remove(box)
                await self._remove_all(added)
                raise error

    async def acquire(
        self,
        image: str,
        *,
        cpuset: list[int] | tuple[int, ...] | None = None,
        memory_mb: int | None = None,
        platform: str | None = None,
        runtime: str | None = None,
        network: str | None = None,
    ) -> tuple[ProcessSandbox, bool]:
        """立即借出待命容器，池空时直接冷启动。借出的容器由调用方删除。"""
        self._check_open()
        key = PoolKey(image, tuple(cpuset) if cpuset is not None else None, memory_mb, platform, runtime, network)
        group = self._group(key)
        if group.ready:
            box = group.ready.popleft()
            self.sandboxes.release_idle_exempt(box)
            self._hits += 1
            self._fill(key, group)
            return box, True
        self._misses += 1
        self._fill(key, group)
        return await self._start(key, idle_exempt=False), False

    def _fill(self, key: PoolKey, group: _Group) -> list[_Refill]:
        tasks = []
        for _ in range(self.size - len(group.ready) - len(group.refills)):
            task = asyncio.create_task(self._refill(key, group))
            group.refills.add(task)
            tasks.append(task)
        return tasks

    async def _refill(self, key: PoolKey, group: _Group) -> ProcessSandbox | Exception:
        task = asyncio.current_task()
        assert task is not None
        started = time.perf_counter()
        try:
            try:
                box = await self._start(key, idle_exempt=True)
            except Exception as e:
                example = f"{type(e).__name__}: {e}"
                _log(f"pool refill failed for {key.image}: {example}")
                self._refill_errors += 1
                if len(self._refill_error_examples) < 3 and example not in self._refill_error_examples:
                    self._refill_error_examples.append(example)
                return e
            self._refill_seconds.append(time.perf_counter() - started)
            if self._closing is not None or task.cancelling():
                removal = asyncio.create_task(self.sandboxes.remove(box))
                try:
                    await asyncio.shield(removal)
                except asyncio.CancelledError:
                    # shield 保住删除任务，这里等它真正结束再让关闭流程继续。
                    await removal
                    raise
            else:
                group.ready.append(box)
            return box
        finally:
            group.refills.discard(task)

    def take_stats(self) -> dict:
        """取出当前计数并清零，补货耗时只记成功的创建。"""
        stats = {
            "hits": self._hits,
            "misses": self._misses,
            "refill_errors": self._refill_errors,
            "refill_error_examples": self._refill_error_examples,
            "refill_seconds": self._refill_seconds,
        }
        self._hits = self._misses = self._refill_errors = 0
        self._refill_error_examples = []
        self._refill_seconds = []
        return stats

    @staticmethod
    async def _wait(tasks: Iterable[_Refill]) -> list[ProcessSandbox | BaseException]:
        # 等待方的取消不应取消池子拥有的补货。
        return await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))

    async def wait_refills(self) -> None:
        """等调用时已在途的补货结束。"""
        await self._wait([task for group in self._groups.values() for task in group.refills])

    async def _remove_all(self, boxes: list[ProcessSandbox]) -> None:
        first_error = None
        for box in boxes:
            try:
                await self.sandboxes.remove(box)
            except Exception as e:
                if first_error is None:
                    first_error = e
        if first_error is not None:
            raise first_error

    async def _close(self) -> None:
        tasks = [task for group in self._groups.values() for task in group.refills]
        if tasks:
            # 给 Docker 客户端留出交回容器 ID 的时间，超时才取消补货。
            _, pending = await asyncio.wait(tasks, timeout=self.close_timeout_s)
            for task in pending:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        errors = [error for task in tasks if not task.cancelled() and (error := task.exception()) is not None]
        boxes = []
        for group in self._groups.values():
            async with group.warm_lock:
                group.refills.clear()  # 尚未开始的任务被取消时不会执行 finally。
                boxes.extend(group.ready)
                group.ready.clear()
        try:
            await self._remove_all(boxes)
        except Exception as e:
            errors.append(e)
        if errors:
            raise errors[0]

    async def aclose(self) -> None:
        """限时等待补货，取消超时任务并删光待命容器。重复调用等待同一次清理。"""
        if self._closing is None:
            self._closing = asyncio.create_task(self._close())
        try:
            await asyncio.shield(self._closing)
        except asyncio.CancelledError:
            await asyncio.shield(self._closing)
            raise
