"""独占 Linux 主机上的 Step 10 对照实验。只用本地 stdio 和固定负载。"""
import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from projectb import mcp_load as load
from projectb.lifecycle import SandboxManager
from projectb.oci_service import OciService
from projectb.pool import SandboxPool
from projectb.sandbox_mcp import serve
from projectb.sandbox_sessions import IMAGE, LIMITS


@dataclass(frozen=True)
class Trial:
    backend: str
    pool: int
    rate: float
    seconds: int
    queue: int = 4
    workers: int = 8
    timeout_s: int = 10
    drain_s: int = 15
    profile: str = "steady"

    @property
    def count(self):
        return round(self.rate * self.seconds)


def arrivals(plan):
    if plan.profile == "burst":
        # 5 秒常态、5 秒过载、10 秒恢复，同一服务和队列不中断。
        return [offset + i / rate for offset, rate, seconds in ((0, 4, 5), (5, 48, 5), (10, 4, 10))
                for i in range(rate * seconds)]
    return [i / plan.rate for i in range(plan.count)]


async def followup(client, sid):
    # Step 9 实测的一次 agent 会话，回放三次思考间隔，重复校验固定计算。
    for gap in (6.683, 7.067, 7.040):
        await asyncio.sleep(gap)
        reply = await load._call(client, "run_python", session_id=sid, name="calc.py")
        if not reply["ok"] or reply["job_id"] is not None or reply["output"].strip() != "9":
            raise load.ToolFailure


def idle():
    import subprocess
    if (subprocess.check_output(["docker", "ps", "-aq"]).strip()
            or any(Path("/var/lib/projectb/oci").glob("projectb-oci-*"))
            or any(Path("/var/tmp").glob("projectb-oci-*"))
            or any(Path("/sys/fs/cgroup").glob("projectb-oci-*"))
            or "projectb-oci-" in Path("/proc/self/mountinfo").read_text()):
        raise RuntimeError("Nonempty engine or OCI state")


def snapshot():
    mem = Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
    return [time.monotonic(), int(mem), Path("/proc/stat").read_text().splitlines()[0],
            [s for s in Path("/proc/diskstats").read_text().splitlines() if " nvme0n1 " in s]]


async def run(out, plan):
    idle()
    out.mkdir()
    args = [str(Path(__file__).resolve()), "_serve", plan.backend, str(plan.pool), str(out.resolve())]
    local = load.StdioServerParameters(command=sys.executable, args=args)
    samples = [snapshot()]
    async with load.stdio_client(local) as (reader, writer), load.ClientSession(reader, writer) as client:
        await client.initialize()
        await client.list_tools()
        samples.append(snapshot())
        rows = [load.Request(i, t) for i, t in enumerate(arrivals(plan))]
        if len(rows) != plan.count:
            raise ValueError("Arrival count mismatch")
        extra = followup if plan.profile == "long" else None
        task = asyncio.create_task(load._run_rows(client, plan, rows, extra))
        while not task.done():
            await asyncio.wait([task], timeout=1)
            samples.append(snapshot())
        rows, elapsed = task.result()
        summary = load.summarize(plan, rows, elapsed)
        (out / "requests.jsonl").write_text("".join(json.dumps(asdict(r)) + "\n" for r in rows))
        (out / "host.json").write_text(json.dumps(samples))
    idle()
    if not (out / "closed").exists() or summary["cleanup_errors"]:
        raise RuntimeError("Unclean exit")
    (out / "report.json").write_text(json.dumps(dict(plan=asdict(plan), summary=summary), indent=2))
    print(out.name, summary["counts"], summary["first_command_ms"], flush=True)
    if summary["counts"]["failed"]:
        raise RuntimeError("Failed request")


async def standby(backend, root):
    idle()
    manager = OciService(IMAGE, memory_mb=512) if backend == "oci" else SandboxManager(idle_timeout_s=float("inf"))
    async with manager, SandboxPool(manager, 2) as pool:
        await pool.warm(IMAGE, **LIMITS)
        group, = pool._groups.values()
        paths = []
        for box in group.ready:
            path, = Path("/sys/fs/cgroup").rglob(f"*{box.container_id}*")
            paths.append(path)
        if len(paths) != 2:
            raise RuntimeError("Incomplete standby pool")
        readings = []
        for _ in range(6):
            mem = sum(int((p / "memory.current").read_text()) for p in paths)
            cpu = sum(int((p / "cpu.stat").read_text().split("usage_usec ")[1].split()[0]) for p in paths)
            readings.append([time.monotonic(), mem, cpu])
            await asyncio.sleep(1)
        (root / f"{backend}.json").write_text(json.dumps(readings))
        print(backend, readings, flush=True)
    idle()


async def main():
    await load.check_local_engine()
    if sys.argv[1] == "_serve":
        _, _, backend, size, folder = sys.argv
        manager = OciService(IMAGE, memory_mb=512) if backend == "oci" else SandboxManager(idle_timeout_s=float("inf"))
        with (Path(folder) / "server.jsonl").open("x") as f:
            await serve(manager, int(size), f)
        (Path(folder) / "closed").touch()
        return
    stage = sys.argv[1]
    root = Path("runs") / stage
    root.mkdir(parents=True)
    if stage == "pilot":
        for backend in ("docker", "oci"):
            for pool in (0, 2):
                await run(root / f"{backend}-{pool}", Trial(backend, pool, 2, 3))
    elif stage == "curve":
        for i, rate in enumerate((4, 8, 12, 16, 24, 32)):
            for backend in (("docker", "oci") if i % 2 == 0 else ("oci", "docker")):
                for pool in ((0, 2) if i % 2 == 0 else (2, 0)):
                    await run(root / f"{backend}-{pool}-{rate}", Trial(backend, pool, rate, 15))
    elif stage == "service":
        pairs = [("docker", 6), ("oci", 14), ("docker", 8), ("oci", 16)]
        for rep, block in enumerate((pairs, pairs[::-1]), 1):
            for backend, rate in block:
                await run(root / f"{backend}-{rate}-{rep}", Trial(backend, 2, rate, 45))
    elif stage == "verify":
        pairs = [("docker", 8), ("oci", 12), ("docker", 12), ("oci", 16)]
        for rep, block in enumerate((pairs, pairs[::-1]), 1):
            for backend, rate in block:
                await run(root / f"{backend}-{rate}-{rep}", Trial(backend, 2, rate, 45))
            backend, rate = ("docker", 10) if rep == 1 else ("oci", 20)
            await run(root / f"{backend}-{rate}", Trial(backend, 2, rate, 30))
    elif stage == "lower":
        for rep in (1, 2):
            for pool in ((0, 2) if rep == 1 else (2, 0)):
                await run(root / f"docker-{pool}-6-{rep}", Trial("docker", pool, 6, 45))
        for backend in ("docker", "oci"):
            await standby(backend, root)
    elif stage == "profiles":
        for backend in ("docker", "oci"):
            for q in (0, 4):
                await run(root / f"{backend}-burst-{q}", Trial(backend, 2, 15, 20, queue=q, profile="burst"))
            await run(root / f"{backend}-long", Trial(backend, 2, 1/3, 36, timeout_s=30,
                                                       drain_s=32, profile="long"))
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    asyncio.run(main())
