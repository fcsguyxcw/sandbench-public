"""在一个容器里跑一道 Terminal-Bench 2.0 题目，从起容器到判分。

流程（照 Harbor 对 2.0 题目的约定，题目格式见 docs/BENCHMARK.md）：
1. 用题目的预构建镜像起容器，按 task.toml 的核数绑定 CPU（调用方分配具体的核）、限制内存；
2. agent 在容器里干活，整体受 [agent].timeout_sec 限制；
3. 把 tests/ 放进容器的 /tests，在同一个容器里跑 `bash /tests/test.sh`，受 [verifier].timeout_sec 限制；
4. 读 /logs/verifier/reward.txt 作为分数。

用法：
    uv run python -m projectb.tbench data/terminal-bench-2/fix-git --out runs/
    uv run python -m projectb.tbench data/terminal-bench-2/fix-git --oracle   # 跑参考解，验证判分链路
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import sys
import time
import tomllib
from contextlib import AsyncExitStack, closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from . import environment
from .llm import ChatCompletionsClient, ModelConfig
from .loop import LoopConfig, TurnResult
from .pricing import PRICES, run_cost
from .lifecycle import SandboxManager
from .sandbox import CommandTimeout, DockerSandbox
from .session import run_session
from .system_prompt import build_system_prompt
from .tools.bash import BASH_PROMPT_SNIPPET, create_bash_tool
from .tools.jobs import JOB_PROMPT_SNIPPET, JobManager, create_footer_hook, create_job_tool
from .trajectory import TrajectoryWriter
from .types import AssistantMessage, Context, Usage, UserMessage

# 预构建镜像只有 amd64（docs/BENCHMARK.md）。在 ARM Mac 上靠仿真运行，只用于开发。
PLATFORM = "linux/amd64"

# pi 的 loop 没有步数上限（它面向交互，用户随时能打断）。评测无人值守，加一个上限防止模型原地打转烧钱；
# 实现为 finish_turn 钩子，loop 本身不变。100 轮是 v1 的拍脑袋值，第 2 步看轨迹里的实际轮数再调。
DEFAULT_MAX_TURNS = 100

# 评分口径（2026-12-04 定）：v1 基线最初用 high 跑，模型太强，给 agent 改动留的提分空间小；改用 low 重跑基线。
DEFAULT_REASONING_EFFORT = "low"

Outcome = Literal["completed", "max_turns", "model_error", "agent_timeout", "oracle"]


@dataclass(kw_only=True)
class TaskSpec:
    name: str
    task_dir: Path
    instruction: str
    image: str
    cpus: int  # 绑核，所以必须是整数
    memory_mb: int
    agent_timeout_s: float
    verifier_timeout_s: float


def load_task(task_dir: Path) -> TaskSpec:
    config = tomllib.loads((task_dir / "task.toml").read_text())
    env = config["environment"]
    if env["cpus"] != int(env["cpus"]) or env["cpus"] < 1:
        raise ValueError(f"{task_dir.name}: cpus = {env['cpus']} is not a whole number of cores")
    return TaskSpec(
        name=task_dir.name,
        task_dir=task_dir,
        instruction=(task_dir / "instruction.md").read_text(),
        image=env["docker_image"],
        cpus=int(env["cpus"]),
        memory_mb=env["memory_mb"],
        agent_timeout_s=config["agent"]["timeout_sec"],
        verifier_timeout_s=config["verifier"]["timeout_sec"],
    )


@dataclass(kw_only=True)
class RunResult:
    task: str
    model: str
    outcome: Outcome
    reward: float | None
    turns: int
    usage: Usage
    cost_usd: float  # 估算值，见 pricing.py
    agent_seconds: float
    verifier_seconds: float
    error: str | None = None


def _sum_usage(messages: list) -> Usage:
    total = Usage()
    for m in messages:
        if isinstance(m, AssistantMessage):
            for key in ("input", "output", "cache_read", "cache_write", "reasoning", "total_tokens"):
                setattr(total, key, getattr(total, key) + getattr(m.usage, key))
    return total


async def _exec_capture(sandbox: DockerSandbox, command: str, timeout: float | None = None) -> tuple[int, str]:
    chunks: list[bytes] = []
    rc = (await sandbox.exec(command, on_data=chunks.append, timeout=timeout)).exit_code
    return rc, b"".join(chunks).decode(errors="replace")


async def _run_agent(
    task: TaskSpec,
    sandbox: DockerSandbox,
    client: ChatCompletionsClient,
    trajectory: TrajectoryWriter,
    max_turns: int,
) -> tuple[Outcome, list, str | None]:
    # 工作目录和环境一次探测完（environment.py），不算 agent 的轮次。
    rc, out = await _exec_capture(sandbox, 'echo "cwd=$(pwd)"\n' + environment.probe_script())
    if rc != 0:
        raise RuntimeError(f"environment probe failed ({rc}): {out}")
    cwd = next(line[4:] for line in out.splitlines() if line.startswith("cwd="))
    env = environment.parse_probe(out)
    trajectory.write({"type": "environment", "cwd": cwd, **asdict(env)})
    # v3 删掉了 edit（v2 里 4,152 次工具调用只用了 4 次），加了 job（后台作业，见 tools/jobs.py）。
    jobs = JobManager(sandbox, emit=trajectory.write)
    tools = [create_bash_tool(sandbox, jobs), create_job_tool(jobs)]
    context = Context(
        system_prompt=build_system_prompt(
            tool_snippets={"bash": BASH_PROMPT_SNIPPET, "job": JOB_PROMPT_SNIPPET},
            cwd=cwd,
            sections={"environment": environment.render(env, cwd)},
        ),
        messages=[],
        tools=tools,
    )
    trajectory.write({"type": "system_prompt", "content": context.system_prompt})

    turns = 0
    hit_max_turns = False

    async def finish_turn(turn: TurnResult) -> Literal["end"] | None:
        nonlocal turns, hit_max_turns
        if turn.message.stop_reason in ("error", "aborted"):
            return None  # 出错的请求没有产生一轮工作；会被重试的那次也不该占用轮数上限（session.py）
        turns += 1
        if turns >= max_turns and turn.tool_results:
            hit_max_turns = True
            return "end"
        return None

    config = LoopConfig(stream_fn=client.complete, finish_turn=finish_turn, after_tool_call=create_footer_hook(jobs))
    try:
        async with asyncio.timeout(task.agent_timeout_s):
            await run_session([UserMessage(content=task.instruction)], context, config, trajectory)
    except TimeoutError:
        # 取消会传到正在执行的 bash 命令，沙箱在容器里杀掉它（sandbox.py），loop 把它的部分输出写进轨迹（interrupted）。
        trajectory.write({"type": "agent_timeout", "timeout_s": task.agent_timeout_s})
        return "agent_timeout", context.messages, None

    last = context.messages[-1]
    if isinstance(last, AssistantMessage) and last.stop_reason in ("error", "aborted"):
        return "model_error", context.messages, last.error_message
    if hit_max_turns:
        trajectory.write({"type": "max_turns", "max_turns": max_turns})
        return "max_turns", context.messages, None
    return "completed", context.messages, None


async def _verify(task: TaskSpec, sandbox: DockerSandbox, out_dir: Path) -> tuple[float | None, str | None]:
    """返回 (分数, 没有分数的原因)。

    分数只在判分测试真的跑了时才算：子集里每道题的 test.sh 都用 pytest 的 ctrf 插件写 /logs/verifier/ctrf.json，
    没有这个文件就是测试没跑起来（例如 qemu 两题判分依赖装不上，test.sh 照样写了 0 分），记为没有分数，
    而不是当成 agent 做错了。新口径 v1 三次全量的 201 次判分里，没写 ctrf.json 的恰好是 qemu 两题的 6 次。
    """
    # 先删掉判分结果文件：agent 和判分脚本在同一个容器里，agent 可能事先写好 reward.txt（或 ctrf.json）；
    # 判分脚本若中途崩溃没覆盖它，就会读到伪造的结果。照 Harbor 的 Verifier._remove_reward_files。
    rc, out = await _exec_capture(
        sandbox,
        "rm -f /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/ctrf.json"
        " && mkdir -p /tests /logs/verifier",
    )
    if rc != 0:
        raise RuntimeError(f"cannot reset /logs/verifier before verifying: {out}")
    await sandbox.copy_in(f"{task.task_dir / 'tests'}/.", "/tests")
    chunks: list[bytes] = []
    timed_out = False
    status = "interrupted"
    try:
        rc = (await sandbox.exec("bash /tests/test.sh", on_data=chunks.append, timeout=task.verifier_timeout_s)).exit_code
        status = f"exit code {rc}"
    except CommandTimeout:
        timed_out = True
        status = f"timed out after {task.verifier_timeout_s} seconds"
    finally:
        # 例如 gVisor Sentry 被 OOM 杀掉时，保留已收到的输出；异常仍交给 harness 记录。
        log = b"".join(chunks).decode(errors="replace")
        (out_dir / "verifier.log").write_text(f"{log}\n[verifier {status}]\n")

    if timed_out:
        return None, f"verifier timed out after {task.verifier_timeout_s} seconds"
    rc, _ = await _exec_capture(sandbox, "test -f /logs/verifier/ctrf.json")
    if rc != 0:
        return None, "verifier did not run the tests: /logs/verifier/ctrf.json was not written"
    rc, reward_text = await _exec_capture(sandbox, "cat /logs/verifier/reward.txt")
    if rc != 0:
        return None, "verifier did not write /logs/verifier/reward.txt"
    return float(reward_text.strip()), None


async def run_task(
    task: TaskSpec,
    out_dir: Path,
    *,
    model_config: ModelConfig | None,
    max_turns: int = DEFAULT_MAX_TURNS,
    cpuset: list[int],
    sandboxes: SandboxManager,
    keep_container: bool = False,
    runtime: str | None = None,
) -> RunResult:
    """model_config 为 None 时跑参考解（oracle），不调模型。cpuset 是分给这道题的核，个数等于 task.cpus。"""
    if len(cpuset) != task.cpus:
        raise ValueError(f"{task.name} needs {task.cpus} cpus, got cpuset {cpuset}")
    if model_config and model_config.model not in PRICES:
        # 跑完才发现没法算钱会丢掉整题结果，所以开跑前就检查。
        raise KeyError(f"no price for model {model_config.model!r}; add it to projectb.pricing.PRICES")
    out_dir.mkdir(parents=True, exist_ok=True)
    with closing(TrajectoryWriter(out_dir / "trajectory.jsonl")) as trajectory:
        model_name = model_config.model if model_config else "oracle"
        trajectory.write(
            {
                "type": "run_start",
                "task": task.name,
                "image": task.image,
                "model": model_name,
                "reasoning_effort": model_config.reasoning_effort if model_config else None,
                "max_turns": max_turns,
                "agent_timeout_s": task.agent_timeout_s,
                "cpuset": cpuset,
                **({"runtime": runtime} if runtime else {}),
            }
        )

        async with AsyncExitStack() as cleanup:
            client = ChatCompletionsClient(model_config) if model_config else None
            if client:
                cleanup.push_async_callback(client.aclose)
            sandbox = await sandboxes.start(
                task.image, keep=keep_container, cpuset=cpuset, memory_mb=task.memory_mb, platform=PLATFORM, runtime=runtime
            )
            if not keep_container:
                cleanup.push_async_callback(sandboxes.remove, sandbox)
            trajectory.write({"type": "sandbox_started", "container_id": sandbox.container_id})
            error: str | None = None
            messages: list = []
            started = time.perf_counter()
            if client is None:
                await sandbox.copy_in(str(task.task_dir / "solution"), "/solution")
                outcome: Outcome = "oracle"
                try:
                    rc, log = await _exec_capture(sandbox, "bash /solution/solve.sh", timeout=task.agent_timeout_s)
                    trajectory.write({"type": "oracle", "exit_code": rc, "output": log})
                except CommandTimeout:
                    # 参考解超时和 agent 超时一样：记下来，照常判分。Harbor 也是记 AgentTimeoutError 后仍跑 verifier。
                    trajectory.write({"type": "agent_timeout", "timeout_s": task.agent_timeout_s})
                    outcome = "agent_timeout"
            else:
                outcome, messages, error = await _run_agent(task, sandbox, client, trajectory, max_turns)
            agent_seconds = time.perf_counter() - started

            started = time.perf_counter()
            reward, verifier_error = await _verify(task, sandbox, out_dir)
            verifier_seconds = time.perf_counter() - started
            if verifier_error:
                error = (error + "\n" if error else "") + verifier_error

        result = RunResult(
            task=task.name,
            model=model_name,
            outcome=outcome,
            reward=reward,
            turns=sum(1 for m in messages if isinstance(m, AssistantMessage)),
            usage=_sum_usage(messages),
            cost_usd=round(run_cost(model_name, messages), 6) if model_config else 0.0,
            agent_seconds=round(agent_seconds, 1),
            verifier_seconds=round(verifier_seconds, 1),
            error=error,
        )
        trajectory.write({"type": "run_end", **asdict(result)})
    # result.json 是续跑的完成标记，进程中断时不能留下半个 JSON。
    pending = out_dir / "result.json.tmp"
    pending.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False) + "\n")
    pending.replace(out_dir / "result.json")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one Terminal-Bench 2.0 task")
    parser.add_argument("task_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--oracle", action="store_true", help="run solution/solve.sh instead of the agent")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT, help='"none" disables thinking')
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--keep-container", action="store_true")
    args = parser.parse_args(argv)

    task = load_task(args.task_dir.resolve())
    model_config = None
    if not args.oracle:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            print("DEEPSEEK_API_KEY is not set", file=sys.stderr)
            return 2
        model_config = ModelConfig(
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            reasoning_effort=None if args.reasoning_effort == "none" else args.reasoning_effort,
        )

    run_name = f"{time.strftime('%Y%m%d-%H%M%S')}-{task.name}-{'oracle' if args.oracle else args.model}"
    out_dir = args.out / run_name
    async def run() -> RunResult:
        async with SandboxManager() as sandboxes:
            return await run_task(
                task,
                out_dir,
                model_config=model_config,
                max_turns=args.max_turns,
                cpuset=list(range(task.cpus)),  # 单题手动跑，从 0 号核开始绑
                sandboxes=sandboxes,
                keep_container=args.keep_container,
            )

    result = asyncio.run(run())
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False))
    print(f"trajectory: {shlex.quote(str(out_dir / 'trajectory.jsonl'))}")
    return 0 if result.error is None else 1


if __name__ == "__main__":
    sys.exit(main())
