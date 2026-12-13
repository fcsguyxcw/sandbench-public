"""沙箱压测（内部实验记录 第 5 步）：一台机器能同时跑多少个沙箱，瓶颈是 CPU、内存还是 IO。

用真实题目测不出沙箱本身的瓶颈：每题独占绑定的核，并发上限由核数决定（harness.py 的 CoreAllocator）。
所以这里用合成负载，只压沙箱的基础设施（dockerd、containerd、overlay 文件系统）：

- N 个并发循环，每个循环在一档的时长内反复做“建容器 → 执行 EXECS 条命令 → 销毁”，一次叫一个周期。
  容器和命令都走真实路径：`SandboxManager.start`（带 owner label、pids 和内存限制）和 `DockerSandbox.exec`（包装脚本）。
- --runtime 换容器运行时（例如 gVisor 的 runsc），不给时用 docker 的默认运行时（runc）。只为在同一台机器上
  顺带测一组 gVisor 的合成数据（2026-12-09 用户定）；隔离方式和真实题目的兼容性留给 内部实验记录 第 7 步。
- --pool-size 预热一次性沙箱（内部实验记录 第 6 步），池空时照常冷启动。建容器列记录取到沙箱的耗时。
- 不绑核：周期里几乎没有计算，绑核只会让并发数被核数卡住，测不到核数以上的情况。内存限制照题目常见的 2GB 给，
  限制不是预留，待命的容器只占几 MB。
- N 从 1 开始翻倍。某一档出现错误就停；吞吐比上一档涨不到 GROWTH_MIN，再多测一档看拐点之后的样子然后停；
  到了 --max-concurrency 也停。拐点 = 吞吐最后一次明显增长的那一档。
- 每秒采样一次宿主机（HostSampler）：CPU、iowait、内存、docker 所在磁盘的忙碌度和读写量、docker 守护进程
  （dockerd、containerd、各容器的 containerd-shim）合计占的 CPU。拐点处哪项先饱和，就是瓶颈。
  runc 是每次建容器时的短命进程，采样抓不到它，它的开销算在 CPU 忙碌度里。

采样只在 Linux 上有意义：Mac 上的 Docker Desktop 把容器跑在虚拟机里，宿主机的 /proc 看不到它们。
本机调试要显式传 --no-sample（报告里写明没采样），否则报错。

输出在 runs/stress-<时间>/：stress.json（参数、主机信息、每档汇总）、cycles.jsonl（每个周期）、
samples.jsonl（每次采样）、report.md。

    uv run python -m projectb.stress --duration 60 --max-concurrency 64
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Awaitable, Callable

from . import hostbench
from .harness import _git_state
from .lifecycle import SandboxManager, list_owned
from .oci import OciManager
from .pool import SandboxPool
from .sandbox import DOCKER_TIMEOUT_S, CommandTimeout, SandboxError, _docker, docker_cpus

DEFAULT_IMAGE = "ubuntu:24.04"
DEFAULT_MEMORY_MB = 2048
EXECS = 3
EXEC_COMMAND = "echo ok"
# 单个操作（建、一条命令、删）超过这么久算错误。正常是亚秒级；卡到这个数说明 docker 已经不堪重负。
OP_TIMEOUT_S = DOCKER_TIMEOUT_S
# 吞吐比上一档涨不到 10% 算不再增长。同一档内的噪声（建容器延迟的抖动）约几个百分点，10% 以上才算真的涨了。
GROWTH_MIN = 1.10
SAMPLE_INTERVAL_S = 1.0
# 两档之间歇一下，让上一档删容器的尾巴（overlay 卸载、shim 退出）不算进下一档。
COOLDOWN_S = 5.0


def _err(stage: str, e: BaseException) -> str:
    if isinstance(e, (TimeoutError, CommandTimeout)):
        return f"{stage}: timed out after {OP_TIMEOUT_S:.0f}s"
    return f"{stage}: {type(e).__name__}: {e}"


async def one_cycle(
    sandboxes: SandboxManager | OciManager,
    image: str,
    *,
    execs: int,
    memory_mb: int,
    runtime: str | None = None,
    network: str | None = None,
    pool: SandboxPool | None = None,
) -> dict:
    """建容器、执行 execs 条命令、销毁。返回各段耗时（秒）；出错时带 error，不抛出。"""
    rec: dict = {}
    t = time.perf_counter()
    try:
        async with asyncio.timeout(OP_TIMEOUT_S):
            if pool is None:
                box = await sandboxes.start(image, memory_mb=memory_mb, runtime=runtime, network=network)
            else:
                box, rec["pool_hit"] = await pool.acquire(image, memory_mb=memory_mb, runtime=runtime, network=network)
    except Exception as e:
        # 超时被取消时 docker run 的客户端可能已经把容器建出来了：它带着我们的 owner label，结束时统一清点（leaked）。
        rec["error"] = _err("create", e)
        return rec
    rec["create_s"] = time.perf_counter() - t
    try:
        rec["exec_s"] = []
        for _ in range(execs):
            out: list[bytes] = []
            t = time.perf_counter()
            # 不再套 asyncio.timeout：exec 自己的超时到点会在容器里杀命令、抛 CommandTimeout（记为错误）。
            # 外面再套一层同样秒数的超时，两边抢着取消，取消路径还要再进一次容器。
            result = await box.exec(EXEC_COMMAND, on_data=out.append, timeout=OP_TIMEOUT_S)
            text = b"".join(out).decode(errors="replace").strip()
            if result.exit_code != 0 or text != "ok":
                raise SandboxError(f"`{EXEC_COMMAND}` returned {result.exit_code} with output {text[:200]!r}")
            rec["exec_s"].append(time.perf_counter() - t)
    except Exception as e:
        rec["error"] = _err("exec", e)
    t = time.perf_counter()
    try:
        async with asyncio.timeout(OP_TIMEOUT_S):
            await sandboxes.remove(box)
        rec["remove_s"] = time.perf_counter() - t
    except Exception as e:
        rec["error"] = (rec["error"] + "; " if "error" in rec else "") + _err("remove", e)
    return rec


async def run_level(
    concurrency: int, duration_s: float, cycle: Callable[[], Awaitable[dict]], on_cycle: Callable[[dict], None]
) -> tuple[float, list[float]]:
    """concurrency 个循环各自做周期，到点后做完手上这个周期就停。
    返回 (这一档实际用的秒数, 每个循环各自停下时用的秒数)：后者是算吞吐的分母（summarize_level）。"""
    started = time.monotonic()
    deadline = started + duration_s
    worker_seconds = [0.0] * concurrency

    async def worker(w: int) -> None:
        while time.monotonic() < deadline:
            begun = time.monotonic() - started
            rec = await cycle()
            rec.update(concurrency=concurrency, worker=w, started_s=round(begun, 3))
            on_cycle(rec)
        worker_seconds[w] = time.monotonic() - started

    await asyncio.gather(*(worker(w) for w in range(concurrency)))
    return time.monotonic() - started, worker_seconds


# ---- 汇总 ----


def percentiles(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    p99 = ordered[0] if len(ordered) == 1 else statistics.quantiles(ordered, n=100, method="inclusive")[98]
    return {"p50": round(statistics.median(ordered), 3), "p99": round(p99, 3), "max": round(ordered[-1], 3)}


HOST_FIELDS = ("cpu_busy_pct", "iowait_pct", "mem_used_mb", "disk_busy_pct", "disk_write_mbps", "docker_cpu_pct")


def summarize_host(samples: list[dict]) -> dict | None:
    if not samples:
        return None
    summary = {}
    for field in HOST_FIELDS:
        values = [s[field] for s in samples if s[field] is not None]
        summary[field] = {"mean": round(statistics.fmean(values), 1), "max": round(max(values), 1)} if values else None
    return summary


def summarize_pool(stats: dict, cycles: list[dict]) -> dict:
    hits, misses = stats["hits"], stats["misses"]
    seconds = stats["refill_seconds"]
    acquire_seconds: dict[bool, list[float]] = {True: [], False: []}
    for cycle in cycles:
        hit = cycle.get("pool_hit")
        if (hit is True or hit is False) and "create_s" in cycle:
            acquire_seconds[hit].append(cycle["create_s"])
    return {
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / (hits + misses) if hits + misses else None,
        "hit_s": percentiles(acquire_seconds[True]),
        "miss_s": percentiles(acquire_seconds[False]),
        "refill_errors": stats["refill_errors"],
        "refill_error_examples": stats["refill_error_examples"],
        "refill_s": percentiles(seconds),
        "refill_mean_s": round(statistics.fmean(seconds), 3) if seconds else None,
    }


def summarize_level(
    concurrency: int, seconds: float, cycles: list[dict], samples: list[dict], *, worker_seconds: list[float]
) -> dict:
    """吞吐 = 各循环自己的成功周期数 ÷ 自己用的秒数，再相加。不用整档的秒数当分母：到点后各循环做完手上的
    周期才停，最慢的那个决定整档的秒数，周期一长（拐点附近）别的循环也被按这个秒数算，吞吐被系统性压低。"""
    ok = [c for c in cycles if "error" not in c]
    ok_by_worker = [0] * concurrency
    for c in ok:
        ok_by_worker[c["worker"]] += 1
    errors = [c["error"] for c in cycles if "error" in c]
    return {
        "concurrency": concurrency,
        "seconds": round(seconds, 1),
        "cycles": len(cycles),
        "ok": len(ok),
        "errors": len(errors),
        "error_examples": list(dict.fromkeys(errors))[:3],
        "throughput_per_min": round(sum(k / t for k, t in zip(ok_by_worker, worker_seconds) if t) * 60, 1),
        "create_s": percentiles([c["create_s"] for c in cycles if "create_s" in c]),
        "exec_s": percentiles([x for c in cycles for x in c.get("exec_s", [])]),
        "remove_s": percentiles([c["remove_s"] for c in cycles if "remove_s" in c]),
        "host": summarize_host(samples),
    }


def stop_reason(levels: list[dict], max_concurrency: int) -> str | None:
    """看已测完的各档，决定停不停；不停返回 None。"""
    last = levels[-1]
    if last["errors"]:
        return f"errors at concurrency {last['concurrency']}"
    flat = [
        i for i in range(1, len(levels))
        if levels[i]["throughput_per_min"] < GROWTH_MIN * levels[i - 1]["throughput_per_min"]
    ]
    if flat and len(levels) - 1 > flat[0]:  # 拐点之后已经多测了一档
        return f"throughput stopped growing at concurrency {levels[flat[0]]['concurrency']}"
    if last["concurrency"] * 2 > max_concurrency:
        return f"reached --max-concurrency {max_concurrency}"
    return None


def knee(levels: list[dict]) -> int | None:
    """吞吐最后一次涨过 GROWTH_MIN 的那一档的并发数；一直在涨（没到拐点）返回 None。"""
    for i in range(1, len(levels)):
        if levels[i]["throughput_per_min"] < GROWTH_MIN * levels[i - 1]["throughput_per_min"]:
            return levels[i - 1]["concurrency"]
    return None


# ---- 宿主机采样（Linux /proc） ----


def parse_cpu(stat_text: str) -> tuple[int, int, int]:
    """/proc/stat 的总 cpu 行 → (总 jiffies, idle, iowait)。guest 已含在 user 里，不重复加。"""
    fields = [int(x) for x in stat_text.splitlines()[0].split()[1:]]
    user, nice, system, idle, iowait, irq, softirq, steal = (fields + [0] * 8)[:8]
    return user + nice + system + idle + iowait + irq + softirq + steal, idle, iowait


def parse_mem_used_mb(meminfo_text: str) -> float:
    kb = {}
    for line in meminfo_text.splitlines():
        key, value = line.split(":", 1)
        kb[key] = int(value.split()[0])
    return (kb["MemTotal"] - kb["MemAvailable"]) / 1024


def parse_disk(diskstats_text: str, device: str) -> tuple[int, int, int]:
    """/proc/diskstats 里 device 那一行 → (读扇区, 写扇区, io_ticks 毫秒)。扇区固定 512 字节。"""
    for line in diskstats_text.splitlines():
        f = line.split()
        if f[2] == device:
            return int(f[5]), int(f[9]), int(f[12])
    raise RuntimeError(f"device {device} not found in /proc/diskstats")


def is_docker_daemon(comm: str) -> bool:
    # containerd-shim-runc-v2 的 comm 被截成 15 个字符 "containerd-shim"
    return comm == "dockerd" or comm.startswith("containerd")


def parse_proc_ticks(stat_text: str) -> int:
    """/proc/<pid>/stat → utime + stime。comm 里可能有空格和括号，从最后一个 ')' 之后数字段。"""
    rest = stat_text.rsplit(")", 1)[1].split()
    return int(rest[11]) + int(rest[12])


def sample_delta(prev: dict, cur: dict, clk_tck: int) -> dict:
    dt = cur["t"] - prev["t"]
    total = cur["cpu"][0] - prev["cpu"][0]
    idle = cur["cpu"][1] - prev["cpu"][1]
    iowait = cur["cpu"][2] - prev["cpu"][2]
    old_disk, disk = prev["disk"], cur["disk"]
    disk_busy = disk_write = None
    if disk is not None and old_disk is not None:
        disk_busy = min(100.0, (disk[2] - old_disk[2]) / (dt * 1000) * 100)
        disk_write = (disk[1] - old_disk[1]) * 512 / 1e6 / dt
    return {
        "t": round(cur["t"], 2),
        "cpu_busy_pct": 100 * (total - idle - iowait) / total if total else 0.0,
        "iowait_pct": 100 * iowait / total if total else 0.0,
        "mem_used_mb": cur["mem_used_mb"],
        "disk_busy_pct": disk_busy,
        "disk_write_mbps": disk_write,
        # 100% = 一个核。按 pid 做差：shim 随容器退出，它累计的 ticks 不能从别的进程的增量里扣掉。
        # 两次采样之间退出的进程，最后这一小段的 ticks 丢了，所以只会略微少算；新进程从 0 算起。
        "docker_cpu_pct": sum(
            max(0, ticks - prev["daemon_ticks"].get(pid, 0)) for pid, ticks in cur["daemon_ticks"].items()
        ) / clk_tck / dt * 100,
    }


def _block_device_of(path: str) -> str | None:
    st = os.stat(path)
    major = os.major(st.st_dev)
    dev = f"{major}:{os.minor(st.st_dev)}"
    link = Path(f"/sys/dev/block/{dev}")
    if not link.exists():
        message = f"{path} is on device {dev}, which is not a block device; cannot sample its disk"
        if major != 0:
            raise RuntimeError(message)
        # tmpfs、overlay 没有对应的块设备，CPU 等宿主机指标仍可采样。
        print(message, file=sys.stderr, flush=True)
        return None
    return Path(os.path.realpath(link)).name


class HostSampler:
    def __init__(self, docker_root: str):
        if not Path("/proc/stat").exists():
            raise RuntimeError(
                "host sampling needs Linux /proc (Docker Desktop runs containers in a VM, host numbers would be "
                "meaningless); pass --no-sample to run without it"
            )
        self.device = _block_device_of(docker_root)
        self.clk_tck = os.sysconf("SC_CLK_TCK")
        self.level: int | None = None
        self._prev = self._snapshot()

    def _daemon_ticks(self) -> dict[int, int]:
        """{pid: 累计 ticks}，只含 docker 守护进程。"""
        ticks = {}
        for d in Path("/proc").iterdir():
            if not d.name.isdigit():
                continue
            try:
                if is_docker_daemon((d / "comm").read_text().strip()):
                    ticks[int(d.name)] = parse_proc_ticks((d / "stat").read_text())
            except (FileNotFoundError, ProcessLookupError):
                pass  # 进程刚退出
        return ticks

    def _snapshot(self) -> dict:
        return {
            "t": time.monotonic(),
            "cpu": parse_cpu(Path("/proc/stat").read_text()),
            "mem_used_mb": round(parse_mem_used_mb(Path("/proc/meminfo").read_text())),
            "disk": parse_disk(Path("/proc/diskstats").read_text(), self.device) if self.device is not None else None,
            "daemon_ticks": self._daemon_ticks(),
        }

    def tick(self) -> dict:
        cur = self._snapshot()
        sample = sample_delta(self._prev, cur, self.clk_tck)
        sample["concurrency"] = self.level
        self._prev = cur
        return sample

    async def run(self, on_sample: Callable[[dict], None]) -> None:
        while True:
            await asyncio.sleep(SAMPLE_INTERVAL_S)
            on_sample(self.tick())


def check_sampler(task: asyncio.Task[None] | None) -> None:
    """采样任务挂了就抛出（fail loud）：否则之后各档的资源列静默变空，报告看着照常。"""
    if task is not None and task.done() and not task.cancelled() and task.exception() is not None:
        raise RuntimeError("host sampling stopped") from task.exception()


# ---- 主流程 ----


async def _host_info() -> dict:
    _, version, _ = await _docker("version", "--format", "{{.Server.Version}}")
    _, root, _ = await _docker("info", "--format", "{{.DockerRootDir}}")
    _, mem, _ = await _docker("info", "--format", "{{.MemTotal}}")
    _, default_runtime, _ = await _docker("info", "--format", "{{.DefaultRuntime}}")
    return {
        "docker_cpus": await docker_cpus(),
        "docker_mem_mb": int(mem.decode().strip()) // (1024 * 1024),
        "docker_version": version.decode().strip(),
        "docker_root": root.decode().strip(),
        "default_runtime": default_runtime.decode().strip(),
        "platform": platform.platform(),
    }


async def _ensure_image(image: str) -> None:
    rc, _, _ = await _docker("image", "inspect", image, check=False)
    if rc != 0:
        print(f"pulling {image} (not timed)", flush=True)
        await _docker("pull", image)


async def run_stress(
    out_dir: Path,
    *,
    image: str = DEFAULT_IMAGE,
    duration_s: float = 60.0,
    max_concurrency: int = 64,
    execs: int = EXECS,
    memory_mb: int = DEFAULT_MEMORY_MB,
    backend: str = "docker",
    runtime: str | None = None,
    network: str | None = None,
    overlay_volatile: bool = False,
    oci_dir: Path | None = None,
    pool_size: int = 0,
    sample: bool = True,
    bench: bool = True,
) -> dict:
    if pool_size < 0:
        raise ValueError("pool size must be nonnegative")
    if backend not in ("docker", "oci"):
        raise ValueError(f"unknown backend {backend!r}; expected 'docker' or 'oci'")
    if backend == "oci":
        if pool_size:
            raise ValueError("--pool-size is only supported with --backend docker")
        if network not in (None, "none"):
            raise ValueError("--backend oci only supports --network none")
        network = "none"
    else:
        if overlay_volatile:
            raise ValueError("--overlay-volatile is only supported with --backend oci")
        if oci_dir is not None:
            raise ValueError("--oci-dir is only supported with --backend oci")

    out_dir.mkdir(parents=True)
    host = await _host_info()
    effective_runtime = runtime or ("runc" if backend == "oci" else host["default_runtime"])
    meta = {
        "backend": backend,
        "image": image,
        # 实际用的运行时：docker 没给 --runtime 时是默认运行时，oci 没给时是 runc
        "runtime": effective_runtime,
        "network": network or "default",
        "overlay_volatile": overlay_volatile if backend == "oci" else None,
        "duration_s": duration_s,
        "max_concurrency": max_concurrency,
        "execs": execs,
        "exec_command": EXEC_COMMAND,
        "memory_mb": memory_mb,
        "pool_size": pool_size,
        "sampled": sample,
        "host": host,
        "host_bench": hostbench.run(out_dir) if bench else None,
        "git": _git_state(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    sample_root = host["docker_root"]
    if backend == "oci":
        probe_path = oci_dir or Path("/var/tmp")
        while not probe_path.exists() and probe_path != probe_path.parent:
            probe_path = probe_path.parent
        sample_root = str(probe_path)
    sampler = HostSampler(sample_root) if sample else None
    meta["disk_sampled"] = sampler is not None and sampler.device is not None
    await _ensure_image(image)

    levels: list[dict] = []
    leaked_count = 0
    leaked_uncleaned: list[str] = []
    manager: SandboxManager | OciManager = (
        OciManager(image, memory_mb=memory_mb, runtime=effective_runtime, volatile=overlay_volatile, work_dir=oci_dir)
        if backend == "oci"
        else SandboxManager()
    )
    with open(out_dir / "cycles.jsonl", "w") as cycles_f, open(out_dir / "samples.jsonl", "w") as samples_f:
        level_samples: list[dict] = []

        def on_sample(s: dict) -> None:
            samples_f.write(json.dumps(s) + "\n")
            if s["concurrency"] is not None:
                level_samples.append(s)

        async with manager as sandboxes:
            sampler_task = asyncio.create_task(sampler.run(on_sample)) if sampler else None
            try:
                # 预热一个周期不计：第一次建容器要把镜像层读进页缓存。
                warm = await one_cycle(sandboxes, image, execs=execs, memory_mb=memory_mb, runtime=runtime, network=network)
                if "error" in warm:
                    raise RuntimeError(f"warm-up cycle failed: {warm['error']}")
                async with (SandboxPool(sandboxes, size=pool_size) if pool_size else nullcontext()) as pool:
                    n = 1
                    while True:
                        level_cycles: list[dict] = []
                        level_samples.clear()

                        def on_cycle(rec: dict) -> None:
                            level_cycles.append(rec)
                            cycles_f.write(json.dumps(rec) + "\n")

                        if pool:
                            await pool.warm(image, memory_mb=memory_mb, runtime=runtime, network=network)
                            pool.take_stats()
                        if sampler:
                            sampler.level = n
                        seconds, worker_seconds = await run_level(
                            n,
                            duration_s,
                            lambda: one_cycle(
                                sandboxes, image, execs=execs, memory_mb=memory_mb, runtime=runtime, network=network, pool=pool
                            ),
                            on_cycle,
                        )
                        if sampler:
                            sampler.level = None
                        if pool:
                            # 档末补货归入本档，等待时间留在采样和吞吐计时窗口之外。
                            await pool.wait_refills()
                        check_sampler(sampler_task)
                        level = summarize_level(n, seconds, level_cycles, list(level_samples), worker_seconds=worker_seconds)
                        if pool:
                            level["pool"] = summarize_pool(pool.take_stats(), level_cycles)
                        levels.append(level)
                        cycles_f.flush()
                        print(
                            f"concurrency {n}: {level['ok']} ok, {level['errors']} errors, "
                            f"{level['throughput_per_min']}/min, create p50 {(level['create_s'] or {}).get('p50')}s",
                            flush=True,
                        )
                        reason = stop_reason(levels, max_concurrency)
                        if reason:
                            break
                        n *= 2
                        await asyncio.sleep(COOLDOWN_S)
            finally:
                sampler_died = sampler_task is not None and sampler_task.done()
                if sampler_task:
                    sampler_task.cancel()
                    await asyncio.gather(sampler_task, return_exceptions=True)
                if isinstance(sandboxes, OciManager):
                    leaked_count, leaked_uncleaned = await sandboxes.cleanup_leaked()
                else:
                    # 统计退出前尚存的容器（迟到创建或删除失败）。manager 退出时还会重试并核对。
                    leaked = [cid for cid, owner in await list_owned() if owner == sandboxes.owner_id]
                    for cid in leaked:
                        await _docker("rm", "-f", cid)
                    if leaked:
                        print(f"removed {len(leaked)} container(s) whose create or remove failed", file=sys.stderr, flush=True)
                    leaked_count = len(leaked)
            if sampler_died:
                check_sampler(sampler_task)

    result = {
        **meta,
        "stop_reason": reason,
        "knee": knee(levels),
        "leaked_containers": leaked_count,
        "leaked_uncleaned": leaked_uncleaned,
        "levels": levels,
    }
    (out_dir / "stress.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (out_dir / "report.md").write_text(render_report(result))
    if leaked_uncleaned:
        raise RuntimeError(f"failed to clean up leaked container(s): {', '.join(leaked_uncleaned)}")
    return result


# ---- 报告 ----


def _p(d: dict | None) -> str:
    return "-" if d is None else f"{d['p50']:.2f} / {d['p99']:.2f}"


def _h(host: dict | None, field: str, key: str, fmt: str = ".0f") -> str:
    return "-" if host is None or host[field] is None else format(host[field][key], fmt)


def render_report(r: dict) -> str:
    h = r["host"]
    backend = r.get("backend", "docker")
    network = r.get("network")
    pool_size = r.get("pool_size", 0)
    runtime_line = f"- 运行时：`{r['runtime']}`"
    if backend != "docker" or network not in (None, "default"):
        parts = [f"后端 `{backend}`", f"运行时 `{r['runtime']}`", f"网络 `{network or 'default'}`"]
        if backend == "oci":
            parts.append(f"overlay volatile `{'on' if r.get('overlay_volatile') else 'off'}`")
        runtime_line = "- 配置：" + "，".join(parts)
    lines = [
        "# 沙箱压测",
        "",
        f"- 主机：{h['docker_cpus']} 核 / {h['docker_mem_mb']} MB，docker {h['docker_version']}，{h['platform']}",
        f"- 主机基准：{json.dumps(r['host_bench'], ensure_ascii=False) if r['host_bench'] else '没测'}",
        runtime_line,
        *([f"- 预热池大小：{pool_size}"] if pool_size else []),
        f"- 负载：镜像 `{r['image']}`，每个周期建容器（内存 {r['memory_mb']} MB，不绑核）→ 执行 {r['execs']} 次 "
        f"`{r['exec_command']}` → 删容器；每档 {r['duration_s']:.0f} 秒",
        f"- 代码：{r['git']['commit']}{'（有未提交改动）' if r['git']['dirty'] else ''}",
        f"- 停止原因：{r['stop_reason']}；拐点：{r['knee'] if r['knee'] is not None else '没到'}",
        "",
    ]
    if not r["sampled"]:
        lines += ["**没有采样宿主机（--no-sample）**：下表的资源列为空，判断不了瓶颈。", ""]
    elif r.get("disk_sampled") is False:
        lines += ["**没有采样磁盘**：Docker 目录不在块设备上（主设备号 0），磁盘列显示 `-`，其余指标照常采样。", ""]
    if r["leaked_containers"]:
        uncleaned = r.get("leaked_uncleaned") or []
        if uncleaned:
            lines += [
                f"**{r['leaked_containers']} 个容器在建或删时出错，其中 {len(uncleaned)} 个未能清理干净**：`{', '.join(uncleaned)}`。",
                "",
            ]
        else:
            lines += [f"**{r['leaked_containers']} 个容器在建或删时出错、没被正常删掉**，结束时已清掉。", ""]
    acquire_label = "取沙箱" if pool_size else "建容器"
    lines += [
        "延迟单位秒，p50 / p99。CPU 忙不含 iowait；docker 进程 CPU 以一个核为 100%。",
        "",
        f"| 并发 | 成功 | 错误 | 吞吐（个/分） | {acquire_label} | 执行命令 | 删容器 | CPU 忙 均/峰 % | iowait 均 % | "
        "内存峰 MB | 磁盘忙 均/峰 % | 磁盘写 均 MB/s | docker 进程 CPU 均/峰 % |"
        + (" 命中 / 未命中（命中率） | 命中延迟 | 未命中延迟 | 补货延迟（p50 / 均） |" if pool_size else ""),
        "|" + "---|" * (17 if pool_size else 13),
    ]
    for lv in r["levels"]:
        host = lv["host"]
        disk_busy = "-" if host is not None and host["disk_busy_pct"] is None else (
            f"{_h(host, 'disk_busy_pct', 'mean')} / {_h(host, 'disk_busy_pct', 'max')}"
        )
        lines.append(
            f"| {lv['concurrency']} | {lv['ok']} | {lv['errors']} | {lv['throughput_per_min']} | "
            f"{_p(lv['create_s'])} | {_p(lv['exec_s'])} | {_p(lv['remove_s'])} | "
            f"{_h(host, 'cpu_busy_pct', 'mean')} / {_h(host, 'cpu_busy_pct', 'max')} | "
            f"{_h(host, 'iowait_pct', 'mean')} | {_h(host, 'mem_used_mb', 'max')} | "
            f"{disk_busy} | "
            f"{_h(host, 'disk_write_mbps', 'mean', '.1f')} | "
            f"{_h(host, 'docker_cpu_pct', 'mean')} / {_h(host, 'docker_cpu_pct', 'max')} |"
        )
        if pool_size:
            pool = lv["pool"]
            rate = "-" if pool["hit_rate"] is None else f"{pool['hit_rate']:.1%}"
            refill = "-" if pool["refill_s"] is None else f"{pool['refill_s']['p50']:.2f} / {pool['refill_mean_s']:.2f}"
            lines[-1] += (
                f" {pool['hits']} / {pool['misses']}（{rate}） | {_p(pool['hit_s'])} | {_p(pool['miss_s'])} | {refill} |"
            )
    errors = [(lv["concurrency"], e) for lv in r["levels"] for e in lv["error_examples"]]
    if errors:
        lines += ["", "错误示例：", ""] + [f"- 并发 {n}：{e}" for n, e in errors]
    if pool_size:
        errors = [(lv["concurrency"], e) for lv in r["levels"] for e in lv["pool"]["refill_error_examples"]]
        if errors:
            lines += ["", "补货错误示例：", ""] + [f"- 并发 {n}：{e}" for n, e in errors]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stress the sandbox: concurrent create/exec/remove cycles")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--duration", type=float, default=60.0, help="seconds per concurrency level")
    parser.add_argument("--max-concurrency", type=int, default=64)
    parser.add_argument("--execs", type=int, default=EXECS, help="commands per cycle")
    parser.add_argument("--memory-mb", type=int, default=DEFAULT_MEMORY_MB)
    parser.add_argument("--backend", choices=("docker", "oci"), default="docker", help="docker (default) or direct oci")
    parser.add_argument("--runtime", help="container runtime, e.g. runc / runsc")
    parser.add_argument("--network", help="docker --network value, e.g. none (oci backend always uses none)")
    parser.add_argument("--overlay-volatile", action="store_true", help="mount overlay with volatile (oci backend only)")
    parser.add_argument("--oci-dir", type=Path, help="working directory for direct oci bundles/rootfs (oci backend only)")
    parser.add_argument("--pool-size", type=int, default=0, help="ready sandboxes per group (0 disables the pool)")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--no-sample", action="store_true", help="skip host sampling (non-Linux only; report says so)")
    parser.add_argument("--no-bench", action="store_true", help="skip the host bench (hostbench.py)")
    args = parser.parse_args(argv)
    if args.pool_size < 0:
        parser.error("--pool-size must be nonnegative")
    if args.backend == "oci":
        if args.pool_size:
            parser.error("--pool-size is only supported with --backend docker")
        if args.network not in (None, "none"):
            parser.error("--backend oci only supports --network none")
    else:
        if args.overlay_volatile:
            parser.error("--overlay-volatile is only supported with --backend oci")
        if args.oci_dir is not None:
            parser.error("--oci-dir is only supported with --backend oci")
    out_dir = args.out / f"stress-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"output: {out_dir}", flush=True)
    asyncio.run(
        run_stress(
            out_dir,
            image=args.image,
            duration_s=args.duration,
            max_concurrency=args.max_concurrency,
            execs=args.execs,
            memory_mb=args.memory_mb,
            backend=args.backend,
            runtime=args.runtime,
            network=args.network,
            overlay_volatile=args.overlay_volatile,
            oci_dir=args.oci_dir,
            pool_size=args.pool_size,
            sample=not args.no_sample,
            bench=not args.no_bench,
        )
    )
    print(f"report: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
