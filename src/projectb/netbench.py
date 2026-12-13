"""独立 netns / veth 建删小基准（内部实验记录 第 7 步）。

Docker vs Direct OCI 的正交对比两侧都用 `--network none` 保持只有一个变量；
这里单独测“给容器建一套 netns + veth + 挂网桥 + 配 IP/路由，再删掉”的延迟、吞吐和 CPU 开销，
用来量化容器网络建删在整周期里的占比。

使用 RFC 2544 基准测试专用网段 `198.18.0.0/16`，启动前检查宿主机路由表避免与云主机 VPC 冲突。
只在 Linux root 下运行（依赖 `ip` 命令操作网络命名空间与网桥）。

    sudo -E env "PATH=$PATH" uv run python -m projectb.netbench --duration 30 --max-concurrency 16
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
import platform
import secrets
import shutil
import sys
import time
from pathlib import Path

from .harness import _git_state
from .sandbox import _kill_client
from .stress import (
    COOLDOWN_S,
    OP_TIMEOUT_S,
    HostSampler,
    check_sampler,
    knee,
    run_level,
    stop_reason,
    summarize_level,
)

# RFC 2544 基准测试保留网段，避免与云主机 VPC（10/8、172.16/12、192.168/16）冲突。
BRIDGE_SUBNET = "198.18.0.0/16"
BRIDGE_CIDR = "198.18.0.1/16"
BRIDGE_GW = "198.18.0.1"


def host_create_batch(ns: str, bridge: str, veth_host: str, veth_ns: str) -> str:
    """宿主机侧 ip -batch 脚本：建 veth 对、宿主端挂网桥并 up、容器端移入 netns。"""
    return (
        f"link add {veth_host} type veth peer name {veth_ns}\n"
        f"link set {veth_host} master {bridge} up\n"
        f"link set {veth_ns} netns {ns}\n"
    )


def ns_create_batch(veth_ns: str, ip_cidr: str, gateway: str = BRIDGE_GW) -> str:
    """netns 内 ip -batch 脚本：起 lo、配 IP、起 veth、加默认路由。"""
    return (
        "link set lo up\n"
        f"addr add {ip_cidr} dev {veth_ns}\n"
        f"link set {veth_ns} up\n"
        f"route add default via {gateway}\n"
    )


def ip_for_index(idx: int) -> str:
    """从 198.18.0.2 开始分配 /16 内的地址（循环复用，最多支持 65000+ 并发）。"""
    offset = (idx % 65000) + 2
    return f"198.18.{offset // 256}.{offset % 256}/16"


async def _ip(*args: str, stdin_text: str | None = None, check: bool = True) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        "ip",
        *args,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await proc.communicate(stdin_text.encode() if stdin_text is not None else None)
    except asyncio.CancelledError:
        await asyncio.shield(_kill_client(proc))
        raise
    rc = proc.returncode if proc.returncode is not None else -1
    if check and rc != 0:
        raise RuntimeError(f"ip {' '.join(args[:3])} failed ({rc}): {stderr.decode(errors='replace').strip()}")
    return rc, stdout, stderr


def overlapping_routes(route_output: str, subnet: str = BRIDGE_SUBNET) -> list[str]:
    """从 `ip route show` 输出中找出所有与 subnet 重叠的明细路由（更短、等长或更具体前缀均覆盖）。"""
    target = ipaddress.ip_network(subnet)
    hits: list[str] = []
    for raw in route_output.splitlines():
        line = raw.strip()
        if not line or line.startswith("default "):
            continue
        dst = line.split()[0]
        try:
            net = ipaddress.ip_network(dst, strict=False)
        except ValueError:
            continue
        if net.version == target.version and net.overlaps(target):
            hits.append(line)
    return hits


async def _check_route_overlap(subnet: str = BRIDGE_SUBNET) -> None:
    """确认宿主机主路由表没有与基准网段重叠的路由（含更短或更具体前缀）。"""
    _, stdout, _ = await _ip("route", "show")
    hits = overlapping_routes(stdout.decode(errors="replace"), subnet)
    if hits:
        raise RuntimeError(f"host routing table already has route(s) overlapping {subnet}: {'; '.join(hits)}")


async def one_cycle(bridge: str, run_id: str, idx: int) -> dict:
    """建 netns + veth + 挂网桥 + 配路由，再删 netns。返回各段耗时（秒）。"""
    token = secrets.token_hex(3)  # 6 hex chars
    ns = f"pbnb-{run_id}-{token}"
    # Linux 网卡名上限 15 字符：p + 4 + h + 6 = 12 字符，带 run_id 方便兜底清残留 veth。
    veth_host = f"p{run_id}h{token}"
    veth_ns = f"p{run_id}n{token}"
    rec: dict = {}
    t = time.perf_counter()
    try:
        async with asyncio.timeout(OP_TIMEOUT_S):
            await _ip("netns", "add", ns)
            await _ip("-batch", "-", stdin_text=host_create_batch(ns, bridge, veth_host, veth_ns))
            await _ip("-n", ns, "-batch", "-", stdin_text=ns_create_batch(veth_ns, ip_for_index(idx)))
    except BaseException as e:
        await asyncio.shield(_ip("netns", "del", ns, check=False))
        await asyncio.shield(_ip("link", "del", veth_host, check=False))
        if isinstance(e, asyncio.CancelledError):
            raise
        rec["error"] = f"create: {type(e).__name__}: {e}"
        return rec
    rec["create_s"] = time.perf_counter() - t

    t = time.perf_counter()
    try:
        async with asyncio.timeout(OP_TIMEOUT_S):
            await _ip("netns", "del", ns)
        rec["remove_s"] = time.perf_counter() - t
    except BaseException as e:
        if isinstance(e, asyncio.CancelledError):
            await asyncio.shield(_ip("netns", "del", ns, check=False))
            await asyncio.shield(_ip("link", "del", veth_host, check=False))
            raise
        rec["error"] = f"remove: {type(e).__name__}: {e}"
    return rec


async def _cleanup_leaked(run_id: str) -> tuple[int, int, list[str]]:
    """清理本轮残留的 netns 和宿主机侧 veth，返回 (成功清理的 netns 数, 成功清理的 veth 数, 清理失败项)。"""
    cleaned_ns = 0
    cleaned_veth = 0
    failures: list[str] = []

    rc, stdout, stderr = await _ip("netns", "list", check=False)
    if rc != 0:
        failures.append(f"ip netns list failed ({rc}): {stderr.decode(errors='replace').strip()}")
    else:
        prefix = f"pbnb-{run_id}-"
        names = [line.split()[0] for line in stdout.decode().splitlines() if line.startswith(prefix)]
        for ns in names:
            drc, _, derr = await _ip("netns", "del", ns, check=False)
            msg = derr.decode(errors="replace").strip()
            if drc == 0:
                cleaned_ns += 1
            elif "no such file" not in msg.lower():
                failures.append(f"netns {ns}: {msg}")

    # Linux 的 netns 销毁（cleanup_net）在内核工作队列里异步回收 veth 对，等一小会儿再扫避免把正在收尾的 veth 误判成残留。
    await asyncio.sleep(0.5)
    rc, stdout, stderr = await _ip("-o", "link", "show", check=False)
    if rc != 0:
        failures.append(f"ip link show failed ({rc}): {stderr.decode(errors='replace').strip()}")
    else:
        veth_prefix = f"p{run_id}h"
        for line in stdout.decode().splitlines():
            parts = line.split(":", 2)
            if len(parts) < 2:
                continue
            ifname = parts[1].strip().split("@", 1)[0]
            if ifname.startswith(veth_prefix):
                drc, _, derr = await _ip("link", "del", ifname, check=False)
                msg = derr.decode(errors="replace").strip()
                if drc == 0:
                    cleaned_veth += 1
                elif "cannot find device" not in msg.lower():
                    failures.append(f"veth {ifname}: {msg}")

    if cleaned_ns or cleaned_veth:
        print(f"cleaned up {cleaned_ns} leaked netns and {cleaned_veth} leaked veth(s)", file=sys.stderr, flush=True)
    if failures:
        print(f"WARNING: netbench cleanup failures: {'; '.join(failures)}", file=sys.stderr, flush=True)
    return cleaned_ns, cleaned_veth, failures


async def run_netbench(
    out_dir: Path,
    *,
    duration_s: float = 30.0,
    max_concurrency: int = 16,
    sample: bool = True,
) -> dict:
    if not Path("/proc/stat").exists():
        raise RuntimeError("netbench requires Linux")
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        raise RuntimeError("netbench requires root (run with sudo)")
    if shutil.which("ip") is None:
        raise RuntimeError("`ip` command (iproute2) not found in PATH")
    await _check_route_overlap()

    out_dir.mkdir(parents=True)
    run_id = secrets.token_hex(2)  # 4 hex chars
    bridge = f"pbnb-{run_id}"
    counter = 0

    def next_idx() -> int:
        nonlocal counter
        counter += 1
        return counter

    sampler = HostSampler("/tmp") if sample else None
    levels: list[dict] = []
    leaked_ns = leaked_veth = 0
    cleanup_failures: list[str] = []

    await _ip("link", "add", bridge, "type", "bridge")
    try:
        await _ip("addr", "add", BRIDGE_CIDR, "dev", bridge)
        await _ip("link", "set", bridge, "up")
        with open(out_dir / "cycles.jsonl", "w") as cycles_f, open(out_dir / "samples.jsonl", "w") as samples_f:
            level_samples: list[dict] = []

            def on_sample(s: dict) -> None:
                samples_f.write(json.dumps(s) + "\n")
                if s["concurrency"] is not None:
                    level_samples.append(s)

            sampler_task = asyncio.create_task(sampler.run(on_sample)) if sampler else None
            try:
                warm = await one_cycle(bridge, run_id, next_idx())
                if "error" in warm:
                    raise RuntimeError(f"warm-up cycle failed: {warm['error']}")
                n = 1
                while True:
                    level_cycles: list[dict] = []
                    level_samples.clear()

                    def on_cycle(rec: dict) -> None:
                        level_cycles.append(rec)
                        cycles_f.write(json.dumps(rec) + "\n")

                    if sampler:
                        sampler.level = n
                    seconds, worker_seconds = await run_level(
                        n, duration_s, lambda: one_cycle(bridge, run_id, next_idx()), on_cycle
                    )
                    if sampler:
                        sampler.level = None
                    check_sampler(sampler_task)
                    level = summarize_level(n, seconds, level_cycles, list(level_samples), worker_seconds=worker_seconds)
                    levels.append(level)
                    cycles_f.flush()
                    print(
                        f"concurrency {n}: {level['ok']} ok, {level['errors']} errors, "
                        f"{level['throughput_per_min']}/min, create p50 {(level['create_s'] or {}).get('p50')}s, "
                        f"remove p50 {(level['remove_s'] or {}).get('p50')}s",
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
                leaked_ns, leaked_veth, cleanup_failures = await _cleanup_leaked(run_id)
            if sampler_died:
                check_sampler(sampler_task)
    finally:
        brc, _, berr = await _ip("link", "del", bridge, check=False)
        if brc != 0:
            msg = f"bridge {bridge}: {berr.decode(errors='replace').strip()}"
            cleanup_failures.append(msg)
            print(f"WARNING: failed to delete {msg}", file=sys.stderr, flush=True)

    result = {
        "duration_s": duration_s,
        "max_concurrency": max_concurrency,
        "sampled": sample,
        "platform": platform.platform(),
        "git": _git_state(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stop_reason": reason,
        "knee": knee(levels),
        "leaked_netns": leaked_ns,
        "leaked_veth": leaked_veth,
        "cleanup_failures": cleanup_failures,
        "levels": levels,
    }
    (out_dir / "netbench.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (out_dir / "report.md").write_text(render_report(result))
    if cleanup_failures:
        raise RuntimeError(f"netbench finished with cleanup failures: {'; '.join(cleanup_failures)}")
    return result


def _p(d: dict | None) -> str:
    return "-" if d is None else f"{d['p50']:.3f} / {d['p99']:.3f}"


def _h(host: dict | None, field: str, key: str) -> str:
    return "-" if host is None or host[field] is None else f"{host[field][key]:.0f}"


def render_report(r: dict) -> str:
    lines = [
        "# netns / veth 建删小基准",
        "",
        f"- 平台：{r['platform']}",
        f"- 负载：每周期建 netns + veth 对 + 挂临时网桥（{BRIDGE_SUBNET}）+ 配 IP/路由 → 删 netns；每档 {r['duration_s']:.0f} 秒",
        f"- 代码：{r['git']['commit']}{'（有未提交改动）' if r['git']['dirty'] else ''}",
        f"- 停止原因：{r['stop_reason']}；拐点：{r['knee'] if r['knee'] is not None else '没到'}",
        "",
        "延迟单位秒，p50 / p99。",
        "",
        "| 并发 | 成功 | 错误 | 吞吐（个/分） | 建 netns+veth | 删 netns | CPU 忙 均/峰 % | iowait 均 % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for lv in r["levels"]:
        host = lv["host"]
        lines.append(
            f"| {lv['concurrency']} | {lv['ok']} | {lv['errors']} | {lv['throughput_per_min']} | "
            f"{_p(lv['create_s'])} | {_p(lv['remove_s'])} | "
            f"{_h(host, 'cpu_busy_pct', 'mean')} / {_h(host, 'cpu_busy_pct', 'max')} | "
            f"{_h(host, 'iowait_pct', 'mean')} |"
        )
    errors = [(lv["concurrency"], e) for lv in r["levels"] for e in lv["error_examples"]]
    if errors:
        lines += ["", "错误示例：", ""] + [f"- 并发 {n}：{e}" for n, e in errors]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Linux netns + veth + bridge create/remove cycles")
    parser.add_argument("--duration", type=float, default=30.0, help="seconds per concurrency level")
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--no-sample", action="store_true", help="skip host CPU sampling")
    args = parser.parse_args(argv)
    out_dir = args.out / f"netbench-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"output: {out_dir}", flush=True)
    asyncio.run(run_netbench(out_dir, duration_s=args.duration, max_concurrency=args.max_concurrency, sample=not args.no_sample))
    print(f"report: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
