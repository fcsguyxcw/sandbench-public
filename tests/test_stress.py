"""沙箱压测（stress.py）：汇总、停止规则、/proc 解析；以及本机 Docker 上的一次小规模端到端。

宿主机采样（HostSampler）读真实 /proc 的部分只在 Linux 上有意义，云上跑压测时验证；这里测解析和差分。
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from projectb import stress
from projectb import sandbox
from projectb.lifecycle import list_owned

from test_lifecycle import needs_docker


def _level(n: int, throughput: float, errors: int = 0) -> dict:
    return {"concurrency": n, "throughput_per_min": throughput, "errors": errors}


# ---- 汇总和停止规则 ----


def test_percentiles() -> None:
    assert stress.percentiles([]) is None
    assert stress.percentiles([0.5]) == {"p50": 0.5, "p99": 0.5, "max": 0.5}
    p = stress.percentiles([float(i) for i in range(1, 101)])
    assert p["p50"] == pytest.approx(50.5) and p["p99"] == pytest.approx(99.01) and p["max"] == 100


def test_summarize_pool() -> None:
    stats = {"hits": 3, "misses": 1, "refill_errors": 2, "refill_error_examples": ["boom"],
             "refill_seconds": [0.1, 0.2, 0.6]}
    cycles = [
        {"pool_hit": True, "create_s": 0.001}, {"pool_hit": True, "create_s": 0.003},
        {"pool_hit": False, "create_s": 0.4}, {"pool_hit": False, "error": "create failed"},
        {"create_s": 0.9},
    ]
    assert stress.summarize_pool(stats, cycles) == {
        "hits": 3, "misses": 1, "hit_rate": 0.75, "refill_errors": 2, "refill_error_examples": ["boom"],
        "hit_s": {"p50": 0.002, "p99": 0.003, "max": 0.003},
        "miss_s": {"p50": 0.4, "p99": 0.4, "max": 0.4},
        "refill_s": {"p50": 0.2, "p99": 0.592, "max": 0.6}, "refill_mean_s": 0.3,
    }
    empty = stress.summarize_pool({**stats, "hits": 0, "misses": 0, "refill_seconds": []}, [])
    assert empty["hit_rate"] is empty["refill_s"] is empty["refill_mean_s"] is None
    assert empty["hit_s"] is empty["miss_s"] is None


def test_negative_pool_size_is_rejected_by_cli(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as e:
        stress.main(["--pool-size", "-1"])
    assert e.value.code == 2
    assert "--pool-size must be nonnegative" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--backend", "oci", "--pool-size", "2"], "--pool-size is only supported with --backend docker"),
        (["--backend", "oci", "--network", "bridge"], "--backend oci only supports --network none"),
        (["--backend", "docker", "--overlay-volatile"], "--overlay-volatile is only supported with --backend oci"),
        (["--backend", "docker", "--oci-dir", "/tmp/x"], "--oci-dir is only supported with --backend oci"),
    ],
)
def test_oci_cli_flag_validation(argv: list[str], expected: str, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as e:
        stress.main(argv)
    assert e.value.code == 2
    assert expected in capsys.readouterr().err


def test_render_report_shows_oci_and_network_config() -> None:
    report = stress.render_report({
        "backend": "oci",
        "network": "none",
        "overlay_volatile": True,
        "host": dict(docker_cpus=8, docker_mem_mb=15000, docker_version="29", platform="Linux"),
        "host_bench": None, "runtime": "runsc", "image": "ubuntu:24.04", "memory_mb": 2048, "execs": 3,
        "exec_command": "echo ok", "duration_s": 60, "git": dict(commit="abc", dirty=False),
        "stop_reason": "done", "knee": None, "sampled": False, "disk_sampled": False, "leaked_containers": 0,
        "pool_size": 0, "levels": [],
    })
    assert "配置：后端 `oci`，运行时 `runsc`，网络 `none`，overlay volatile `on`" in report


@pytest.mark.parametrize("pool_size", [0, 4])
def test_render_report_with_cpu_samples_but_no_disk(pool_size: int) -> None:
    sample = dict(cpu_busy_pct=42, iowait_pct=6, mem_used_mb=1024, disk_busy_pct=None,
                  disk_write_mbps=None, docker_cpu_pct=25)
    level = stress.summarize_level(1, 1, [{"worker": 0}], [sample], worker_seconds=[1])
    assert level["host"]["disk_busy_pct"] is level["host"]["disk_write_mbps"] is None
    assert level["host"]["cpu_busy_pct"] == {"mean": 42, "max": 42}
    if pool_size:
        level["pool"] = stress.summarize_pool({
            "hits": 3, "misses": 1, "refill_errors": 1, "refill_error_examples": ["ValueError: boom"],
            "refill_seconds": [0.1, 0.2, 0.6],
        }, [{"pool_hit": True, "create_s": 0.01}, {"pool_hit": False, "create_s": 0.4}])
    report = stress.render_report({
        "host": dict(docker_cpus=2, docker_mem_mb=2048, docker_version="1", platform="Linux"),
        "host_bench": None, "runtime": "runc", "image": "img", "memory_mb": 128, "execs": 1,
        "exec_command": "echo ok", "duration_s": 1, "git": dict(commit="abc", dirty=False),
        "stop_reason": "done", "knee": None, "sampled": True, "disk_sampled": False, "leaked_containers": 0,
        "pool_size": pool_size, "levels": [level],
    })
    assert "| 42 / 42 | 6 | 1024 | - | - | 25 / 25 |" in report
    assert "**没有采样磁盘**：Docker 目录不在块设备上（主设备号 0）" in report
    assert ("| 取沙箱 |" in report) == bool(pool_size)
    assert ("| 建容器 |" in report) == (pool_size == 0)
    assert ("预热池大小：4" in report) == bool(pool_size)
    assert ("命中 / 未命中（命中率）" in report) == bool(pool_size)
    assert ("补货延迟（p50 / 均）" in report) == bool(pool_size)
    assert ("| 命中延迟 | 未命中延迟 |" in report) == bool(pool_size)
    assert ("3 / 1（75.0%） | 0.01 / 0.01 | 0.40 / 0.40 | 0.20 / 0.30" in report) == bool(pool_size)
    assert ("并发 1：ValueError: boom" in report) == bool(pool_size)


def test_summarize_level_counts_errors_and_only_successful_cycles_in_throughput() -> None:
    cycles = [
        {"worker": 0, "create_s": 0.1, "exec_s": [0.01, 0.02], "remove_s": 0.2},
        {"worker": 1, "create_s": 0.3, "exec_s": [0.03], "error": "exec: SandboxError: boom", "remove_s": 0.2},
        {"worker": 2, "error": "create: timed out after 120s"},
        {"worker": 3, "error": "create: timed out after 120s"},
    ]
    lv = stress.summarize_level(4, 30.0, cycles, [], worker_seconds=[30.0] * 4)
    assert (lv["cycles"], lv["ok"], lv["errors"]) == (4, 1, 3)
    assert lv["throughput_per_min"] == 2.0
    assert lv["error_examples"] == ["exec: SandboxError: boom", "create: timed out after 120s"]  # 去重
    assert lv["create_s"]["max"] == 0.3  # 出错的周期，已经测到的段照样计入延迟
    assert lv["exec_s"]["max"] == 0.03
    assert lv["host"] is None


def test_throughput_divides_each_workers_cycles_by_its_own_time() -> None:
    # 到点后每个循环做完手上的周期才停：worker 1 的最后一个周期很长，拖到 80 秒。
    # 用整档的 80 秒当分母会把 worker 0 也按 80 秒算，吞吐被压低（12 / 80 × 60 = 9.0）。
    cycles = [{"worker": 0}] * 6 + [{"worker": 1}] * 6
    lv = stress.summarize_level(2, 80.0, cycles, [], worker_seconds=[60.0, 80.0])
    assert lv["throughput_per_min"] == pytest.approx((6 / 60 + 6 / 80) * 60)


def test_errors_stop_the_ramp() -> None:
    assert stress.stop_reason([_level(1, 100), _level(2, 200, errors=1)], 64) == "errors at concurrency 2"


def test_flat_throughput_gets_one_more_level_then_stops_and_knee_is_the_last_growing_level() -> None:
    levels = [_level(1, 100), _level(2, 200), _level(4, 380), _level(8, 400)]
    assert stress.stop_reason(levels, 64) is None  # 8 没再涨，再测一档 16 看拐点之后
    assert stress.knee(levels) == 4
    levels.append(_level(16, 500))  # 噪声让 16 又涨了一点，也照样停：拐点按第一次不涨算
    assert stress.stop_reason(levels, 64) == "throughput stopped growing at concurrency 8"
    assert stress.knee(levels) == 4


def test_max_concurrency_stops_the_ramp_and_no_knee_while_still_growing() -> None:
    levels = [_level(1, 100), _level(2, 200), _level(4, 400)]
    assert stress.stop_reason(levels, 4) == "reached --max-concurrency 4"
    assert stress.stop_reason(levels, 8) is None
    assert stress.knee(levels) is None


# ---- /proc 解析 ----


def test_parse_cpu_mem_disk_and_process_ticks() -> None:
    assert stress.parse_cpu("cpu  100 5 50 800 20 3 2 1 0 0\ncpu0 1 2 3 4\n") == (981, 800, 20)
    assert stress.parse_mem_used_mb("MemTotal:       16384000 kB\nMemFree: 1 kB\nMemAvailable:   12288000 kB\n") == 4000
    diskstats = (
        " 253       0 vda 1 0 100 0 2 0 300 0 0 40 0 0 0 0 0\n"
        " 253       1 vda1 1 0 80 0 2 0 200 0 0 30 0 0 0 0 0\n"
    )
    assert stress.parse_disk(diskstats, "vda1") == (80, 200, 30)
    with pytest.raises(RuntimeError, match="sdz"):
        stress.parse_disk(diskstats, "sdz")
    # comm 里可以有空格和右括号
    stat = "4242 (containerd-shim) S 1 4242 4242 0 -1 4194560 100 0 0 0 70 30 0 0 20 0 12 0 1 0 0"
    assert stress.parse_proc_ticks(stat) == 100
    assert stress.parse_proc_ticks(stat.replace("(containerd-shim)", "(a) b)")) == 100
    assert [c for c in ["dockerd", "containerd", "containerd-shim", "docker-proxy", "bash"] if stress.is_docker_daemon(c)] == [
        "dockerd", "containerd", "containerd-shim",
    ]


def test_sample_delta() -> None:
    prev = {"t": 10.0, "cpu": (1000, 600, 100), "mem_used_mb": 900, "disk": (0, 0, 1000), "daemon_ticks": {1: 500}}
    cur = {"t": 12.0, "cpu": (2000, 1100, 200), "mem_used_mb": 1000, "disk": (0, 3_906_250, 2000), "daemon_ticks": {1: 700}}
    s = stress.sample_delta(prev, cur, clk_tck=100)
    assert s["cpu_busy_pct"] == pytest.approx(40.0)  # 1000 jiffies 里 idle 500、iowait 100
    assert s["iowait_pct"] == pytest.approx(10.0)
    assert s["disk_busy_pct"] == pytest.approx(50.0)  # 2 秒里忙了 1000 毫秒
    assert s["disk_write_mbps"] == pytest.approx(1000.0)  # 3,906,250 扇区 × 512 字节 / 2 秒
    assert s["docker_cpu_pct"] == pytest.approx(100.0)  # 2 秒 200 ticks = 一个核
    assert s["mem_used_mb"] == 1000


def test_host_sampler_on_tmpfs_keeps_cpu_sampling(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    snapshots = iter(["cpu 10 0 0 90 0\n", "cpu 50 0 0 150 0\n"])
    proc = {"/proc/stat": lambda: next(snapshots),
            "/proc/meminfo": lambda: "MemTotal: 4096 kB\nMemAvailable: 2048 kB\n"}
    monkeypatch.setattr(stress, "Path", lambda path: SimpleNamespace(
        exists=lambda: path == "/proc/stat", read_text=lambda: proc[path](),
    ))
    monkeypatch.setattr(stress, "os", SimpleNamespace(
        stat=lambda path: SimpleNamespace(st_dev=os.makedev(0, 42)),
        major=os.major, minor=os.minor, sysconf=os.sysconf,
    ))
    monkeypatch.setattr(stress.HostSampler, "_daemon_ticks", lambda self: {})
    sampler = stress.HostSampler("/tmp/docker")
    assert sampler.device is None
    sample = sampler.tick()
    assert sample["cpu_busy_pct"] == 40 and sample["mem_used_mb"] == 2
    assert sample["disk_busy_pct"] is sample["disk_write_mbps"] is None
    assert capsys.readouterr().err.splitlines() == [
        "/tmp/docker is on device 0:42, which is not a block device; cannot sample its disk",
    ]


def test_exited_shims_do_not_eat_the_daemons_cpu() -> None:
    # 两次采样之间一个 shim（pid 2，累计 1000 ticks）随容器退出，又起了一个新 shim（pid 3）。
    # 按总和做差会得到 (700 + 20) - (500 + 1000) < 0，dockerd 本秒的 200 ticks 被吃掉。
    base = {"cpu": (1000, 600, 100), "mem_used_mb": 0, "disk": (0, 0, 0)}
    prev = {**base, "t": 10.0, "daemon_ticks": {1: 500, 2: 1000}}
    cur = {**base, "t": 12.0, "daemon_ticks": {1: 700, 3: 20}}
    assert stress.sample_delta(prev, cur, clk_tck=100)["docker_cpu_pct"] == pytest.approx(110.0)


def test_a_dead_sampler_fails_loud() -> None:
    async def main() -> None:
        async def broken() -> None:
            raise ValueError("bad /proc line")

        task = asyncio.create_task(broken())
        await asyncio.sleep(0)
        stress.check_sampler(task)

    with pytest.raises(RuntimeError, match="host sampling stopped") as e:
        asyncio.run(main())
    assert isinstance(e.value.__cause__, ValueError)
    stress.check_sampler(None)  # --no-sample


def test_final_level_counts_late_refill_and_persists_disk_sampling_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> dict:
        async def sample_forever(_):
            await asyncio.Event().wait()

        sampler = SimpleNamespace(device=None, level=None, run=sample_forever)
        manager = MagicMock()
        manager.__aenter__ = AsyncMock(return_value=manager)
        manager.__aexit__ = AsyncMock()
        box = object()

        async def start(*args, **kwargs):
            if manager.start.await_count == 1:
                return box  # 预热。
            assert sampler.level is None
            raise ValueError("late refill failed")

        manager.start = AsyncMock(side_effect=start)

        async def cycle(sandboxes, image, *, pool=None, **kwargs):
            if pool is None:
                return {}  # 页缓存热身。
            assert await pool.acquire(image, memory_mb=kwargs["memory_mb"]) == (box, True)
            return {"pool_hit": True, "create_s": 0.01}

        async def run_level(concurrency, duration_s, cycle, on_cycle):
            assert sampler.level == 1
            on_cycle({"worker": 0, **await cycle()})
            return 1.0, [1.0]

        host = dict(docker_root="/tmp/docker", default_runtime="runc", docker_cpus=1, docker_mem_mb=1024,
                    docker_version="1", platform="Linux")
        monkeypatch.setattr(stress, "_host_info", AsyncMock(return_value=host))
        monkeypatch.setattr(stress, "_ensure_image", AsyncMock())
        monkeypatch.setattr(stress, "list_owned", AsyncMock(return_value=[]))
        monkeypatch.setattr(stress, "HostSampler", lambda _: sampler)
        monkeypatch.setattr(stress, "SandboxManager", lambda: manager)
        monkeypatch.setattr(stress, "one_cycle", cycle)
        monkeypatch.setattr(stress, "run_level", run_level)
        return await stress.run_stress(tmp_path / "out", max_concurrency=1, pool_size=1, bench=False)

    result = asyncio.run(scenario())
    (level,) = result["levels"]
    assert level["errors"] == 0 and level["seconds"] == 1.0
    assert level["pool"]["refill_errors"] == 1
    assert level["pool"]["refill_error_examples"] == ["ValueError: late refill failed"]
    saved = json.loads((tmp_path / "out" / "stress.json").read_text())
    assert saved["sampled"] is True and saved["disk_sampled"] is False


def test_cancelled_docker_call_kills_its_client(monkeypatch: pytest.MonkeyPatch) -> None:
    # 建容器超时被取消时，docker 客户端不能留在后台接着跑。
    procs: list[asyncio.subprocess.Process] = []
    real = asyncio.create_subprocess_exec

    async def fake_exec(*args, **kwargs):
        proc = await real("sleep", "30", **kwargs)
        procs.append(proc)
        return proc

    monkeypatch.setattr(sandbox.asyncio, "create_subprocess_exec", fake_exec)

    async def main() -> None:
        task = asyncio.create_task(sandbox._docker("run", "-d", "img"))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert procs[0].returncode is not None


@pytest.mark.skipif(sys.platform == "linux", reason="Linux 有 /proc")
def test_sampling_without_proc_fails_loud() -> None:
    with pytest.raises(RuntimeError, match="--no-sample"):
        stress.HostSampler("/")


# ---- 运行时 ----


@pytest.mark.parametrize("runtime, expected", [(None, []), ("runsc", ["--runtime", "runsc"])])
def test_runtime_flag_only_when_given(monkeypatch: pytest.MonkeyPatch, runtime: str | None, expected: list[str]) -> None:
    calls: list[tuple[str, ...]] = []

    async def fake_docker(*args: str, **kwargs):
        calls.append(args)
        return 0, b"cid\n", b""

    monkeypatch.setattr(sandbox, "_docker", fake_docker)
    asyncio.run(sandbox.DockerSandbox.start("img", runtime=runtime))
    args = list(calls[0])
    flags = args[: args.index("--entrypoint")]
    got = flags[flags.index("--runtime") : flags.index("--runtime") + 2] if "--runtime" in flags else []
    assert got == expected


# ---- 需要 Docker ----


@pytest.mark.docker
@needs_docker
@pytest.mark.parametrize("pool_size", [0, 2])
def test_small_ramp_end_to_end(tmp_path: Path, pool_size: int) -> None:
    before = asyncio.run(list_owned())
    result = asyncio.run(
        stress.run_stress(
            tmp_path / "out", duration_s=1.0, max_concurrency=2, execs=2, sample=False, bench=False, pool_size=pool_size,
        )
    )
    assert [lv["concurrency"] for lv in result["levels"]] == [1, 2]
    default_runtime = subprocess.run(
        ["docker", "info", "--format", "{{.DefaultRuntime}}"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert result["runtime"] == default_runtime  # 没给 --runtime：记下 docker 实际用的默认运行时
    assert result["stop_reason"] == "reached --max-concurrency 2"
    for lv in result["levels"]:
        assert lv["ok"] >= 1 and lv["errors"] == 0
        assert lv["create_s"]["p50"] >= 0 and lv["exec_s"]["p50"] > 0 and lv["remove_s"]["p50"] > 0
        if pool_size:
            assert lv["pool"]["hits"] >= lv["concurrency"]
            assert lv["pool"]["hits"] + lv["pool"]["misses"] == lv["cycles"]
            assert lv["pool"]["refill_errors"] == 0
        else:
            assert lv["create_s"]["p50"] > 0 and "pool" not in lv
    assert result["leaked_containers"] == 0
    assert asyncio.run(list_owned()) == before  # 没留下容器
    cycles = [json.loads(line) for line in (tmp_path / "out" / "cycles.jsonl").read_text().splitlines()]
    assert len(cycles) == sum(lv["cycles"] for lv in result["levels"])
    assert all(len(c["exec_s"]) == 2 for c in cycles)
    assert all(("pool_hit" in c) == bool(pool_size) for c in cycles)
    if pool_size:
        for lv in result["levels"]:
            level_cycles = [c for c in cycles if c["concurrency"] == lv["concurrency"]]
            hits = sum(c["pool_hit"] for c in level_cycles)
            assert hits == lv["pool"]["hits"]
            assert lv["pool"]["hit_rate"] == hits / lv["cycles"]
            assert lv["pool"]["hit_s"] == stress.percentiles([c["create_s"] for c in level_cycles if c["pool_hit"]])
            assert lv["pool"]["miss_s"] == stress.percentiles([c["create_s"] for c in level_cycles if not c["pool_hit"]])
    report = (tmp_path / "out" / "report.md").read_text()
    assert "没有采样宿主机" in report and "| 2 |" in report
    assert "没有采样磁盘" not in report
    assert f"运行时：`{default_runtime}`" in report
    saved = json.loads((tmp_path / "out" / "stress.json").read_text())
    assert saved["pool_size"] == result["pool_size"] == pool_size
    assert saved["disk_sampled"] is result["disk_sampled"] is False
    assert saved["levels"] == result["levels"]
