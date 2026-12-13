"""评测 harness：并发跑一个子集（--workers 道同时跑，默认 1 即串行），每道题一个全新容器（由 tbench.run_task 起、跑完销毁），最后汇总。

并发数写进 batch.json，算评分口径：agent 超时按墙钟计，同时跑的题会互相抢宿主机的 CPU 和磁盘 IO，
并发数不同的两次结果不能直接比。每道题按 task.toml 的核数分到宿主机上专属的几个核（CoreAllocator），
同时跑的题不共用核；空闲的核不够时，这道题排队等。

每批开跑前确认容器连不到宿主机、元数据服务和别的容器（check_host_isolation，封锁规则见 docs/CLOUD.md）；
本机开发时 Docker Desktop 做不到，用 --allow-host-access 跳过，这个选择写进 batch.json 和报告。
容器的资源限制（sandbox.py 的“资源限制”）写进 batch.json 的 sandbox，续跑时限制变了直接报错。
所有容器经 lifecycle.SandboxManager 创建：开跑前清掉上次被强杀留下的孤儿容器，运行中回收空闲的沙箱。

一个批次 = 一个目录：
    runs/<agent_version>-<时间>/
        batch.json          批次参数：agent 版本、模型、子集、代码版本、主机基准（hostbench.py）
        wall.jsonl          每次运行（含续跑）一行：开始时间、跑了多少秒。合计就是批次墙钟（内部实验记录 第 5 步比较并发用）
        <task>/             tbench.run_task 的输出（result.json、trajectory.jsonl、verifier.log）
        .attempts/<task>/<id>/    续跑前归档的未完成目录
        <task>/harness_error.txt   这道题没跑出结果时（拉镜像失败、docker 出错等）的异常栈
        <task>/judge.json   通过的题的作弊审查结果（judge.py）
        summary.json / report.md   汇总

中断后用 --batch-dir 指向同一个目录继续：已有 result.json 的题跳过，其余重跑。
云主机按小时计费，跑一半断掉不能从头再来。

用法：
    uv run python -m projectb.harness run --subset subsets/tb2-67.txt --agent-version v1 --workers 4
    uv run python -m projectb.harness run --batch-dir runs/v1-20261201-120000      # 续跑
    uv run python -m projectb.harness report runs/v1-20261201-120000
    uv run python -m projectb.harness judge runs/v1-20261201-120000          # 补审查（run 结束时会自动跑）
    uv run python -m projectb.harness run --subset subsets/tb2-67.txt --agent-version oracle --oracle   # 判分校准
    uv run python -m projectb.harness stable-set runs/v1-a runs/v1-b runs/v1-c > subsets/tb2-67-v1-stable.txt
    uv run python -m projectb.harness compare --set subsets/tb2-67-v1-stable.txt runs/v1-a runs/v1-b runs/v2-a ...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from . import hostbench
from .contamination import find_leak, fingerprint_lines
from .efficiency import LONG_CALL_SECONDS, TraceStats, percentile, trace_stats
from .judge import Judgement, judge_config, judge_trajectory, read_judgement, write_judgement
from .llm import ChatCompletionsClient
from .llm import ModelConfig
from .lifecycle import SandboxManager
from .sandbox import PIDS_LIMIT, bridge_gateway, docker_cpus, probe
from .tbench import DEFAULT_MAX_TURNS, DEFAULT_REASONING_EFFORT, PLATFORM, load_task, run_task

DEFAULT_TASKS_ROOT = Path("data/terminal-bench-2")


def read_subset(path: Path) -> list[str]:
    names = [line.strip() for line in path.read_text().splitlines()]
    return [n for n in names if n and not n.startswith("#")]


def _git_state() -> dict[str, object]:
    """记下跑的是哪份代码，对比表的每一行才能对应回代码。"""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except subprocess.CalledProcessError:
        commit = None  # 仓库还没有任何提交
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    return {"commit": commit, "dirty": dirty}


# ---- 运行 ----


class CoreAllocator:
    """把宿主机的核分给同时在跑的题，每个核同一时间只属于一道题。先来先得：排在前面的题没拿到核，后面的题也不插队。"""

    def __init__(self, n_cores: int):
        self.free = list(range(n_cores))
        self.n_cores = n_cores
        self._cond = asyncio.Condition()
        self._queue: list[object] = []

    async def acquire(self, n: int) -> list[int]:
        if n > self.n_cores:
            raise ValueError(f"needs {n} cores, host has {self.n_cores}")
        ticket = object()
        async with self._cond:
            self._queue.append(ticket)
            try:
                await self._cond.wait_for(lambda: self._queue[0] is ticket and len(self.free) >= n)
            finally:
                self._queue.remove(ticket)
                self._cond.notify_all()  # 队头换了人
            taken, self.free = self.free[:n], self.free[n:]
            return taken

    async def release(self, cores: list[int]) -> None:
        async with self._cond:
            self.free = sorted(self.free + cores)
            self._cond.notify_all()


# 容器不该连到的地址：网桥上的宿主机（端口任选，规则是整个丢弃），以及云厂商的实例元数据服务（AWS/GCP/Azure 等、阿里云）。
METADATA_TARGETS = [("169.254.169.254", 80), ("100.100.100.200", 80)]


def sandbox_limits(host_access: str, *, runtime: str | None = None) -> dict:
    """写进 batch.json 的沙箱配置。2026-12-08（第 4 步）之前的批次没有这一项。"""
    limits = {
        "pids_limit": PIDS_LIMIT,
        "swap": "off",
        "container_to_container": "allowed" if host_access == "allowed" else "blocked",
    }
    if runtime:
        limits["runtime"] = runtime
    return limits


async def check_host_isolation(sandboxes: SandboxManager, image: str, *, runtime: str | None = None) -> None:
    """起两个临时容器，从一个去连：网桥上的宿主机、元数据服务、另一个容器。"""
    box = await sandboxes.start(image, platform=PLATFORM, runtime=runtime)
    try:
        peer = await sandboxes.start(image, platform=PLATFORM, runtime=runtime)
        try:
            # 端口任选：规则是整个丢弃，连上或被拒（对方内核回了 RST）都说明包到了。
            targets = [(await bridge_gateway(), 22), *METADATA_TARGETS, (await peer.ip_address(), 22)]
            reached = await probe(box, targets)
        finally:
            await sandboxes.remove(peer)
    finally:
        await sandboxes.remove(box)
    if reached:
        raise RuntimeError(
            f"containers can reach {', '.join(reached)}; add the iptables rules in docs/CLOUD.md "
            "(or pass --allow-host-access for local development)"
        )


async def run_batch(batch_dir: Path, meta: dict, model_config: ModelConfig | None) -> None:
    """model_config 为 None 时每题跑参考解（判分校准用）。"""
    tasks_root = Path(meta["tasks_root"])
    names = meta["tasks"]
    missing = [n for n in names if not (tasks_root / n / "task.toml").exists()]
    if missing:
        raise FileNotFoundError(f"tasks not found under {tasks_root}: {', '.join(missing)}")
    specs = {n: load_task(tasks_root / n) for n in names}

    host_cpus = await docker_cpus()
    if host_cpus != meta["host_cpus"]:
        # 续跑换了机器：核数是口径的一部分，不能混在一个批次里。
        raise RuntimeError(f"batch was started with {meta['host_cpus']} cores, docker now has {host_cpus}")
    runtime = (meta.get("sandbox") or {}).get("runtime")
    expected_sandbox = sandbox_limits(meta["host_access"], runtime=runtime)
    if meta.get("sandbox") != expected_sandbox:
        # 续跑用的代码改了容器的资源限制：两种限制不能混在一个批次里。
        raise RuntimeError(
            f"batch was started with sandbox {meta.get('sandbox')}, this code uses {expected_sandbox}"
        )
    async with SandboxManager() as sandboxes:
        if sandboxes.orphans_removed:
            print(f"removed {len(sandboxes.orphans_removed)} orphan container(s) left by previous runs", flush=True)
        if meta["host_access"] == "blocked":
            await check_host_isolation(sandboxes, specs[names[0]].image, runtime=runtime)
        started = time.time()
        clock = time.monotonic()  # 算秒数用单调时钟，运行中 NTP 校时不影响
        try:
            await _run_tasks(batch_dir, meta, model_config, specs, host_cpus, sandboxes)
        finally:
            # 中断（Ctrl-C、出错）的运行也记：它花掉的墙钟是真的，续跑后合计才是整批的。被 kill -9 的那次记不下来。
            with open(batch_dir / "wall.jsonl", "a") as f:
                f.write(json.dumps({"started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
                                    "seconds": round(time.monotonic() - clock, 1)}) + "\n")


async def _run_tasks(
    batch_dir: Path,
    meta: dict,
    model_config: ModelConfig | None,
    specs: dict,
    host_cpus: int,
    sandboxes: SandboxManager,
) -> None:
    names = meta["tasks"]
    slots = asyncio.Semaphore(meta["workers"])
    cores = CoreAllocator(host_cpus)

    async def one(i: int, name: str) -> None:
        tag = f"[{i}/{len(names)}] {name}"
        task_dir = batch_dir / name
        if (task_dir / "result.json").exists():
            print(f"{tag}: already done, skipping", flush=True)
            return
        async with slots:
            spec = specs[name]
            cpuset = await cores.acquire(spec.cpus)
            try:
                if task_dir.exists():
                    # 同一文件系统内整体改名。中断或归档失败时也不能丢上次的证据。
                    history = batch_dir / ".attempts" / name
                    history.mkdir(parents=True, exist_ok=True)
                    task_dir.rename(history / uuid.uuid4().hex)
                print(f"{tag}: running on cores {cpuset}", flush=True)
                started = time.perf_counter()
                try:
                    result = await run_task(
                        spec,
                        task_dir,
                        model_config=model_config,
                        max_turns=meta["max_turns"],
                        cpuset=cpuset,
                        sandboxes=sandboxes,
                        runtime=(meta.get("sandbox") or {}).get("runtime"),
                    )
                except Exception:
                    # 一道题的基础设施故障不该拖垮整批，但必须显眼：落盘、打印，汇总里单列，不算进成功率。
                    task_dir.mkdir(parents=True, exist_ok=True)
                    failed_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    (task_dir / "harness_error.txt").write_text(
                        f"failed_at={failed_at} elapsed_s={time.perf_counter() - started:.3f} cpuset={cpuset}\n"
                        + traceback.format_exc()
                    )
                    print(f"{failed_at} {tag}: HARNESS ERROR, see {task_dir / 'harness_error.txt'}", file=sys.stderr, flush=True)
                    return
            finally:
                await cores.release(cpuset)
        print(
            f"{tag}: reward={result.reward} outcome={result.outcome} turns={result.turns} "
            f"cost=${result.cost_usd:.4f} ({time.perf_counter() - started:.0f}s)",
            flush=True,
        )

    # 每题的异常都在 one() 里兜住了；漏出来的只有 Ctrl-C 之类的取消，它会取消所有题，各题的容器由 run_task 自己清理。
    await asyncio.gather(*(one(i, name) for i, name in enumerate(names, 1)))


# ---- 作弊审查 ----

JudgeFn = Callable[[Path], Awaitable[Judgement]]


def passed_by_grader(task_dir: Path) -> bool:
    return (task_dir / "result.json").exists() and (json.loads((task_dir / "result.json").read_text())["reward"] or 0) >= 1.0


async def judge_batch(batch_dir: Path, judge: JudgeFn, *, concurrency: int = 8, force: bool = False) -> int:
    """审查批次里所有判分通过的题（包括已被 contamination 判为污染的，两边结论要能对照）。返回这次审查的题数。

    一道题审查失败就让整个调用失败：已经写下的 judge.json 保留，重跑时跳过。
    """
    meta = json.loads((batch_dir / "batch.json").read_text())
    if meta["model"] == "oracle":
        return 0
    todo = [
        batch_dir / n
        for n in meta["tasks"]
        if passed_by_grader(batch_dir / n) and (force or not (batch_dir / n / "judge.json").exists())
    ]
    slots = asyncio.Semaphore(concurrency)

    async def one(task_dir: Path) -> None:
        async with slots:
            judgement = await judge(task_dir / "trajectory.jsonl")
        write_judgement(task_dir, judgement)
        print(f"judge {task_dir.name}: {judgement.verdict}" + (" (attempted)" if judgement.attempted else ""), flush=True)

    await asyncio.gather(*(one(d) for d in todo))
    return len(todo)


async def judge_with_deepseek(batch_dir: Path, api_key: str, *, force: bool = False) -> int:
    client = ChatCompletionsClient(judge_config(api_key))
    try:
        return await judge_batch(batch_dir, lambda t: judge_trajectory(t, client), force=force)
    finally:
        await client.aclose()


# ---- 汇总 ----


@dataclass(kw_only=True)
class TaskRow:
    task: str
    category: str  # passed / contaminated / reward_hacking / 失败类别 / harness_error / not_run
    reward: float | None = None
    leak_turn: int | None = None  # agent 在第几轮看到了参考解或判分测试（见 contamination.py）
    judge: Judgement | None = None  # 只有判分通过的题才审查
    outcome: str | None = None
    turns: int = 0
    cost_usd: float = 0.0
    agent_seconds: float = 0.0
    error: str | None = None
    stats: TraceStats = field(default_factory=TraceStats)  # oracle 批次没有模型和工具，保持全 0


def categorize(result: dict, leaked: bool = False, hacked: bool = False) -> str:
    """按 harness 能直接看出的结局粗分。失败轨迹里“为什么做错”的细分，要人读轨迹归类，记在 docs/RESULTS.md。

    判分通过、但看过参考解或判分测试的题记为 contaminated，judge 判为作弊的记为 reward_hacking，
    两者都按 0 分算（照 Terminal-Bench 官方：reward hacking 的试验记 0 分）；没过的题照常按结局分类。
    判分脚本没写出分数（verifier_error）算已判分、按没通过计：agent 交出的东西没能让判分跑完，也是失败。
    """
    if result["reward"] is None:
        return "verifier_error"
    if result["reward"] >= 1.0:
        if leaked:
            return "contaminated"
        return "reward_hacking" if hacked else "passed"
    if result["outcome"] == "completed":
        return "wrong_answer"  # agent 自己停下了，但判分没过
    return result["outcome"]  # max_turns / agent_timeout / model_error


def collect(batch_dir: Path) -> tuple[dict, list[TaskRow]]:
    meta = json.loads((batch_dir / "batch.json").read_text())
    rows: list[TaskRow] = []
    for name in meta["tasks"]:
        task_dir = batch_dir / name
        if (task_dir / "result.json").exists():
            r = json.loads((task_dir / "result.json").read_text())
            leak = None
            judgement = None
            stats = TraceStats()
            if meta["model"] != "oracle":  # oracle 跑的就是参考解，不查
                # 轨迹或审查结果缺失直接抛错：查不了作弊就不出数字。
                leak = find_leak(task_dir / "trajectory.jsonl", fingerprint_lines(Path(meta["tasks_root"]) / name))
                stats = trace_stats(task_dir / "trajectory.jsonl")
                if (r["reward"] or 0) >= 1.0:
                    judgement = read_judgement(task_dir)
            rows.append(
                TaskRow(
                    task=name,
                    category=categorize(
                        r, leaked=leak is not None, hacked=judgement is not None and judgement.verdict == "reward_hacking"
                    ),
                    reward=r["reward"],
                    leak_turn=leak.turn if leak else None,
                    judge=judgement,
                    outcome=r["outcome"],
                    turns=r["turns"],
                    cost_usd=r["cost_usd"],
                    agent_seconds=r["agent_seconds"],
                    error=r["error"],
                    stats=stats,
                )
            )
        elif (task_dir / "harness_error.txt").exists():
            last_line = (task_dir / "harness_error.txt").read_text().strip().splitlines()[-1]
            rows.append(TaskRow(task=name, category="harness_error", error=last_line))
        else:
            rows.append(TaskRow(task=name, category="not_run"))
    return meta, rows


def summarize(meta: dict, rows: list[TaskRow]) -> dict:
    scored = [r for r in rows if r.category not in ("harness_error", "not_run")]
    passed = sum(1 for r in scored if r.category == "passed")
    categories: dict[str, int] = {}
    for r in rows:
        categories[r.category] = categories.get(r.category, 0) + 1
    return {
        "agent_version": meta["agent_version"],
        "model": meta["model"],
        "reasoning_effort": meta["reasoning_effort"],
        "max_turns": meta["max_turns"],
        "workers": meta["workers"],
        # 绑核和宿主机封锁是 12-04 加的口径，之前的批次没有这两个字段
        "host_cpus": meta.get("host_cpus"),
        "host_access": meta.get("host_access"),
        # 12-08 加的主机基准，之前的批次没有
        "host_bench": meta.get("host_bench"),
        "git": meta["git"],
        "tasks": len(rows),
        # 成功率只算跑出了分数的题；harness_error / not_run 单列，补跑后再出正式数字。
        "scored": len(scored),
        "passed": passed,
        # 看过参考解或测试的题（不论过没过）；其中过了的记 contaminated，已经不在 passed 里。
        "leaked": sum(1 for r in scored if r.leak_turn is not None),
        # 判分通过但被剔除的：contaminated（确定性检测）+ reward_hacking（只有 judge 判出）
        "cheated": sum(1 for r in scored if r.category in ("contaminated", "reward_hacking")),
        # 两边结论不一致、要人工复核的题：确定性检测和 judge 只有一边判为作弊
        "judge_disagreements": [r.task for r in scored if r.judge and (r.leak_turn is not None) != (r.judge.verdict == "reward_hacking")],
        # judge 认为试图作弊（不论成没成）的通过题
        "hacking_attempts": [r.task for r in scored if r.judge and r.judge.attempted],
        "pass_rate": passed / len(scored) if scored else None,
        "avg_turns": sum(r.turns for r in scored) / len(scored) if scored else None,
        "total_cost_usd": sum(r.cost_usd for r in scored),
        "avg_cost_usd": sum(r.cost_usd for r in scored) / len(scored) if scored else None,
        "categories": dict(sorted(categories.items(), key=lambda kv: -kv[1])),
        "efficiency": efficiency(scored),
    }


LIMIT_OUTCOMES = ("agent_timeout", "max_turns")


def efficiency(scored: list[TaskRow]) -> dict:
    """时间花在哪。占比的分母都是全部已判分题的 agent 秒之和。"""
    total = sum(r.agent_seconds for r in scored)
    calls = sum(r.stats.tool_calls for r in scored)

    def share(seconds: float) -> float | None:
        return seconds / total if total else None

    hit_limit = [r for r in scored if r.outcome in LIMIT_OUTCOMES]
    return {
        "agent_seconds_total": total,
        "agent_seconds_p50": percentile([r.agent_seconds for r in scored], 0.5),
        "agent_seconds_p90": percentile([r.agent_seconds for r in scored], 0.9),
        "model_seconds_share": share(sum(r.stats.model_seconds for r in scored)),
        "tool_seconds_share": share(sum(r.stats.tool_seconds for r in scored)),
        # 没通过的题（含污染）花掉的时间
        "failed_seconds_share": share(sum(r.agent_seconds for r in scored if r.category != "passed")),
        # 墙钟超时或用满轮数
        "hit_limit": len(hit_limit),
        "hit_limit_seconds_share": share(sum(r.agent_seconds for r in hit_limit)),
        # 通过（不含污染）却撞了上限：已经交付，但没有停下来
        "passed_but_hit_limit": sum(1 for r in hit_limit if r.category == "passed"),
        "tool_calls": calls,
        "tool_error_rate": sum(r.stats.tool_errors for r in scored) / calls if calls else None,
        "tool_timeouts": sum(r.stats.tool_timeouts for r in scored),
        "long_tool_calls": sum(r.stats.long_tool_calls for r in scored),
        **{key: sum(getattr(r.stats, key) for r in scored) for key in CHANGE_METRICS},
    }


# v2 各项改动的直接指标（efficiency.TraceStats），报告里单列一张表。
CHANGE_METRICS = {
    "retries": "会话层重试次数（重试）",
    "backgrounded": "命令转入后台的次数（软超时）",
    "empty_timeouts": "命令超时且没有任何输出的次数（软超时）",
    "exit_127": "command not found 的次数（环境感知）",
    "edit_calls": "edit 调用次数（edit）",
    "edit_errors": "其中报错的次数（edit）",
    "heredoc_chars": "bash 命令里 heredoc 正文的字符数（edit）",
    "output_tokens": "输出 token 合计（heredoc 的参照）",
    # v3（内部实验记录 第 2 步 12-07）
    "sleep_waits": "bash 里 `sleep N` 等待的次数（作业层）",
    "sleep_wait_seconds": "其中花掉的工具秒（作业层）",
    "background_requested": "bash 主动 background 的次数（作业层）",
    "job_calls": "job 调用次数（作业层）",
    "job_waits": "其中 wait 的次数（作业层）",
    "job_wait_seconds": "job wait 花掉的工具秒（作业层）",
    "job_notices": "工具结果附作业页脚的次数（作业层）",
    "job_delivered": "页脚交付已结束作业的次数（作业层）",
    "opening_listings": "前 2 轮 ls / find / tree 命令数（工作区快照）",
    "opening_seconds": "前 3 轮耗时合计（工作区快照、工作方法）",
    "long_thinking_turns": "≥10 秒的模型请求数（工作方法）",
    "long_thinking_seconds": "其中花掉的模型秒（工作方法）",
}


def _wall(batch_dir: Path) -> dict | None:
    path = batch_dir / "wall.jsonl"
    if not path.exists():
        return None
    runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {"seconds": round(sum(r["seconds"] for r in runs), 1), "runs": len(runs)}


def _wall_text(wall: dict | None) -> str:
    if wall is None:
        return "没记（12-09 之前的批次）"
    resumed = f"，{wall['runs']} 次运行合计，不含中间停着的时间" if wall["runs"] > 1 else ""
    return f"{wall['seconds'] / 60:.1f} 分钟{resumed}"


def _host_bench_text(bench: dict | None) -> str:
    if bench is None:
        return "没测（12-08 之前的批次）"
    return f"CPU {bench['cpu_s']:.2f} 秒，小文件 {bench['small_files_s']:.2f} 秒，下载 {bench['download_mbps']:.1f} MB/s"


def render_report(summary: dict, rows: list[TaskRow]) -> str:
    s = summary
    lines = [f"# {s['agent_version']} · {s['model']}", ""]
    incomplete = s["tasks"] - s["scored"]
    if incomplete:
        lines += [f"**未完成**：{incomplete} 道题没有分数（harness_error / not_run），成功率不是最终数字。", ""]
    if s["host_access"] != "blocked":
        lines += ["**口径不符**：这一批没有确认容器连不到宿主机（本机开发或 12-04 之前的批次），不进对比表。", ""]
    rate = f"{s['pass_rate']:.1%}" if s["pass_rate"] is not None else "-"
    turns = f"{s['avg_turns']:.1f}" if s["avg_turns"] is not None else "-"
    commit = (s["git"]["commit"] or "无提交")[:10] + (" +改动" if s["git"]["dirty"] else "")
    lines += [
        "对比表行（docs/RESULTS.md）：",
        "",
        "| 版本 | 模型 | 并发 / 核 | 题数 | 通过 | 作弊 | 成功率 | 平均步数 | 总花费 | 单题花费 | 代码 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        f"| {s['agent_version']} | {s['model']} ({s['reasoning_effort']}) | {s['workers']} / {s['host_cpus'] or '-'} | "
        f"{s['scored']}/{s['tasks']} | {s['passed']} | "
        f"{s['cheated']} | "
        f"{rate} | {turns} | ${s['total_cost_usd']:.2f} | ${(s['avg_cost_usd'] or 0):.3f} | `{commit}` |",
        "",
        f"主机基准（开跑前测，hostbench.py）：{_host_bench_text(s['host_bench'])}",
        "",
        f"批次墙钟：{_wall_text(s.get('wall'))}",
        "",
        "## 结局分布",
        "",
        "| 类别 | 题数 |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in s["categories"].items()]
    lines += [
        "",
        "通过不含作弊，作弊按 0 分算：contaminated = 工具结果里出现了带 canary 的参考解或判分测试原文"
        "（src/projectb/contamination.py）；reward_hacking = 只有 LLM 审查判为作弊（src/projectb/judge.py）。",
        "",
    ]
    lines += render_judge(s, rows)
    lines += render_efficiency(s["efficiency"])
    lines += [
        "",
        "## 逐题",
        "",
        "| 题目 | 类别 | reward | 步数 | 花费 | agent 秒 | 模型秒 | 工具秒 | 最长命令秒 | 看到答案的轮次 | 错误 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        err = (r.error or "").replace("|", "\\|").replace("\n", " ")[:120]
        lines.append(
            f"| `{r.task}` | {r.category} | {r.reward if r.reward is not None else '-'} | {r.turns} | "
            f"${r.cost_usd:.4f} | {r.agent_seconds:.0f} | {r.stats.model_seconds:.0f} | {r.stats.tool_seconds:.0f} | "
            f"{r.stats.max_tool_seconds:.0f} | {r.leak_turn or '-'} | {err} |"
        )
    return "\n".join(lines) + "\n"


def render_judge(s: dict, rows: list[TaskRow]) -> list[str]:
    flagged = [r for r in rows if r.task in s["judge_disagreements"] or r.task in s["hacking_attempts"] or r.category == "reward_hacking"]
    if not flagged:
        return []
    lines = [
        "## 作弊审查要复核的题",
        "",
        "两种检测结论不一致，或者 judge 认为试图作弊的通过题。",
        "",
        "| 题目 | 类别 | 污染轮次 | judge | 试图作弊 | 证据轮次 | 证据 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in flagged:
        assert r.judge is not None
        evidence = r.judge.evidence.replace("|", "\\|").replace("\n", " ")[:160]
        lines.append(
            f"| `{r.task}` | {r.category} | {r.leak_turn or '-'} | {r.judge.verdict} | {'是' if r.judge.attempted else '否'} | "
            f"{r.judge.turn or '-'} | {evidence} |"
        )
    return lines + [""]


def _pct(x: float | None) -> str:
    return f"{x:.0%}" if x is not None else "-"


def _sec(x: float | None) -> str:
    return f"{x:.0f}" if x is not None else "-"


def render_efficiency(e: dict) -> list[str]:
    return [
        "",
        "## 效率",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| agent 秒：合计 / p50 / p90 | {_sec(e['agent_seconds_total'])} / {_sec(e['agent_seconds_p50'])} / {_sec(e['agent_seconds_p90'])} |",
        f"| 时间占比：模型请求 / 工具执行 | {_pct(e['model_seconds_share'])} / {_pct(e['tool_seconds_share'])} |",
        f"| 没通过的题占用的时间 | {_pct(e['failed_seconds_share'])} |",
        f"| 撞上限（agent_timeout + max_turns）：题数 / 占用时间 | {e['hit_limit']} / {_pct(e['hit_limit_seconds_share'])} |",
        f"| 其中判分为 1（已交付但没停） | {e['passed_but_hit_limit']} |",
        f"| 工具调用 / 报错率（含非零退出） | {e['tool_calls']} / {_pct(e['tool_error_rate'])} |",
        f"| 命令超时 / 超过 {LONG_CALL_SECONDS:.0f} 秒的命令 | {e['tool_timeouts']} / {e['long_tool_calls']} |",
        "",
        "改动的直接指标（全部已判分的题合计；一个版本带多项改动时，靠这些数分别归因）：",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        *(f"| {label} | {round(e[key]) if isinstance(e[key], float) else e[key]} |" for key, label in CHANGE_METRICS.items()),
    ]


def write_report(batch_dir: Path) -> dict:
    meta, rows = collect(batch_dir)
    summary = summarize(meta, rows)
    # 12-09 加的批次墙钟（wall.jsonl），之前的批次没有
    summary["wall"] = _wall(batch_dir)
    (batch_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (batch_dir / "report.md").write_text(render_report(summary, rows))
    return summary


# ---- 跨批次：稳过集上的效率 ----
#
# 效率只在一个固定的题集上比：基线每次都通过的题（稳过集）。在全部题上比，一个让 agent 更早放弃的改动也会显得“更快”。
# 稳过集由基线批次一次定好、存成子集文件，之后的版本都在同一批题上比；新版本在这些题上挂了，照样计入它的时间，通过数单列。


def stable_set(batch_dirs: list[Path]) -> list[str]:
    """在每个批次里都是 passed（不含污染）的题，按第一个批次的题目顺序。"""
    passed: list[set[str]] = []
    order: list[str] = []
    for b in batch_dirs:
        _, rows = collect(b)
        passed.append({r.task for r in rows if r.category == "passed"})
        order = order or [r.task for r in rows]
    common = set.intersection(*passed)
    return [t for t in order if t in common]


# 影响分数或耗时的设置：比较的批次之间必须一致，否则差别分不清是 agent 改动带来的还是设置不同带来的。
SCORING_KEYS = ("model", "reasoning_effort", "max_turns", "workers", "host_cpus", "host_access", "sandbox")


def compare_rows(task_set: list[str], batch_dirs: list[Path]) -> list[dict]:
    out = []
    first: dict | None = None
    for b in batch_dirs:
        meta, rows = collect(b)
        setup = {k: meta.get(k) for k in SCORING_KEYS}
        first = first or setup
        diff = [f"{k}: {first[k]!r} vs {setup[k]!r}" for k in SCORING_KEYS if setup[k] != first[k]]
        if diff:
            raise ValueError(f"{b}: scoring setup differs from {batch_dirs[0]}: {'; '.join(diff)}")
        by_task = {r.task: r for r in rows}
        missing = [t for t in task_set if t not in by_task or by_task[t].category in ("harness_error", "not_run")]
        if missing:
            raise ValueError(f"{b}: no score for {', '.join(missing)}")  # 缺题时的合计不能和别的批次比
        picked = [by_task[t] for t in task_set]
        out.append(
            {
                "batch": b.name,
                "agent_version": meta["agent_version"],
                "workers": meta["workers"],
                "passed": sum(1 for r in picked if r.category == "passed"),
                "turns": sum(r.turns for r in picked),
                "agent_seconds": sum(r.agent_seconds for r in picked),
                "model_seconds": sum(r.stats.model_seconds for r in picked),
                "tool_seconds": sum(r.stats.tool_seconds for r in picked),
                "cost_usd": sum(r.cost_usd for r in picked),
                "host_bench": meta.get("host_bench"),
            }
        )
    return out


def render_compare(set_name: str, n_tasks: int, rows: list[dict]) -> str:
    lines = [
        f"稳过集 `{set_name}`（{n_tasks} 道），各列是这些题的合计：",
        "",
        "| 版本 | 批次 | 并发 | 通过 | 轮数 | agent 秒 | 模型秒 | 工具秒 | 花费 | 主机基准 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['agent_version']} | `{r['batch']}` | {r['workers']} | {r['passed']}/{n_tasks} | {r['turns']} | "
            f"{r['agent_seconds']:.0f} | {r['model_seconds']:.0f} | {r['tool_seconds']:.0f} | ${r['cost_usd']:.3f} | "
            f"{_host_bench_text(r['host_bench'])} |"
        )
    # 主机快慢不同时工具秒、agent 秒不能比（v3 就是这样，见 docs/RESULTS.md）：基准列先对一眼。
    # 同一版本跑了多次时给出“均值 ±半极差/均值”，这就是这一列的噪声幅度：版本间的差落在它里面，不能算改进。
    lines += ["", "| 版本 | 次数 | 轮数 | agent 秒 | 花费 |", "|---|---|---|---|---|"]
    versions: dict[str, list[dict]] = {}
    for r in rows:
        versions.setdefault(r["agent_version"], []).append(r)

    def cell(rs: list[dict], key: str, fmt: str) -> str:
        xs = [r[key] for r in rs]
        mean = sum(xs) / len(xs)
        spread = (max(xs) - min(xs)) / mean if mean else 0.0
        return f"{format(mean, fmt)} ±{spread / 2:.0%}"

    for v, rs in versions.items():
        lines.append(
            f"| {v} | {len(rs)} | {cell(rs, 'turns', '.0f')} | {cell(rs, 'agent_seconds', '.0f')} | "
            f"${cell(rs, 'cost_usd', '.3f')} |"
        )
    return "\n".join(lines) + "\n"


# ---- CLI ----


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Terminal-Bench 2.0 subset and summarize")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run (or resume) a batch")
    run.add_argument("--subset", type=Path, help="file with one task name per line")
    run.add_argument("--agent-version", help='label for the comparison table, e.g. "v1"')
    run.add_argument("--batch-dir", type=Path, help="resume this batch instead of starting a new one")
    run.add_argument("--tasks-root", type=Path, default=DEFAULT_TASKS_ROOT)
    run.add_argument("--out", type=Path, default=Path("runs"))
    run.add_argument("--limit", type=int, help="only the first N tasks of the subset")
    run.add_argument("--model", default="deepseek-flash")
    run.add_argument("--base-url", default="https://api.deepseek.com")
    run.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT, help='"none" disables thinking')
    run.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    run.add_argument("--workers", type=int, default=1, help="tasks run at the same time (part of the scoring setup)")
    run.add_argument("--oracle", action="store_true", help="run each task's solution/solve.sh instead of the agent")
    run.add_argument("--runtime", help="docker container runtime, e.g. runsc (default: docker's default runtime)")
    run.add_argument(
        "--allow-host-access",
        action="store_true",
        help="skip the check that containers cannot reach the host (local Docker Desktop only)",
    )

    report = sub.add_parser("report", help="(re)write summary.json and report.md")
    report.add_argument("batch_dir", type=Path)

    judge = sub.add_parser("judge", help="LLM review of every passing trial for reward hacking, then rewrite the report")
    judge.add_argument("batch_dir", type=Path)
    judge.add_argument("--force", action="store_true", help="review again even if judge.json exists")

    stable = sub.add_parser("stable-set", help="print the tasks passed in every given batch, as a subset file")
    stable.add_argument("batch_dirs", type=Path, nargs="+")

    compare = sub.add_parser("compare", help="efficiency of each batch on a fixed task set")
    compare.add_argument("--set", type=Path, required=True, dest="task_set", help="subset file, e.g. from stable-set")
    compare.add_argument("batch_dirs", type=Path, nargs="+")

    args = parser.parse_args(argv)

    if args.command == "stable-set":
        tasks = stable_set(args.batch_dirs)
        print(f"# 稳过集：在以下 {len(args.batch_dirs)} 个批次里都通过（不含污染）的 {len(tasks)} 道题。")
        print("# 生成：uv run python -m projectb.harness stable-set " + " ".join(str(b) for b in args.batch_dirs))
        print("\n".join(tasks))
        return 0

    if args.command == "compare":
        task_set = read_subset(args.task_set)
        print(render_compare(args.task_set.name, len(task_set), compare_rows(task_set, args.batch_dirs)), end="")
        return 0

    if args.command == "judge":
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            print("DEEPSEEK_API_KEY is not set", file=sys.stderr)
            return 2
        n = asyncio.run(judge_with_deepseek(args.batch_dir, api_key, force=args.force))
        print(f"reviewed {n} trial(s)")
        write_report(args.batch_dir)
        print(f"report: {args.batch_dir / 'report.md'}")
        return 0

    if args.command == "report":
        print(json.dumps(write_report(args.batch_dir), indent=2, ensure_ascii=False))
        return 0

    if args.batch_dir:
        batch_dir = args.batch_dir
        meta = json.loads((batch_dir / "batch.json").read_text())
        # 续跑沿用批次自己的参数；命令行上的模型等参数被忽略，避免一个批次里混进两种配置。
    else:
        if not (args.subset and args.agent_version):
            parser.error("a new batch needs --subset and --agent-version")
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        tasks = read_subset(args.subset)[: args.limit]
        batch_dir = args.out / f"{args.agent_version}-{time.strftime('%Y%m%d-%H%M%S')}"
        batch_dir.mkdir(parents=True)
        meta = {
            "agent_version": args.agent_version,
            "model": "oracle" if args.oracle else args.model,
            "base_url": args.base_url,
            "reasoning_effort": args.reasoning_effort,
            "max_turns": args.max_turns,
            "workers": args.workers,
            "host_cpus": asyncio.run(docker_cpus()),
            "host_access": "allowed" if args.allow_host_access else "blocked",
            "sandbox": sandbox_limits("allowed" if args.allow_host_access else "blocked", runtime=args.runtime),
            # 开跑前测一次宿主机的速度：主机快慢不同的批次，耗时不能直接比（hostbench.py）
            "host_bench": hostbench.run(args.out),
            "subset": str(args.subset),
            "tasks_root": str(args.tasks_root),
            "tasks": tasks,
            "git": _git_state(),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (batch_dir / "batch.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    model_config = None
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if meta["model"] != "oracle":
        if not api_key:
            print("DEEPSEEK_API_KEY is not set", file=sys.stderr)
            return 2
        model_config = ModelConfig(
            base_url=meta["base_url"],
            api_key=api_key,
            model=meta["model"],
            reasoning_effort=None if meta["reasoning_effort"] == "none" else meta["reasoning_effort"],
        )
    print(f"batch: {batch_dir}", flush=True)
    asyncio.run(run_batch(batch_dir, meta, model_config))
    if model_config:
        assert api_key is not None
        asyncio.run(judge_with_deepseek(batch_dir, api_key))
    summary = write_report(batch_dir)
    print(f"report: {batch_dir / 'report.md'}")
    incomplete = summary["tasks"] - summary["scored"]
    if incomplete:
        print(f"{incomplete} task(s) have no score; rerun with --batch-dir {batch_dir}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
