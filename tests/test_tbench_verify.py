"""判分：分数只能来自这一次判分脚本的运行，不能来自 agent 事先留在容器里的文件。"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from projectb.lifecycle import SandboxManager
from projectb.sandbox import DockerSandbox
from projectb.tbench import TaskSpec, _verify, run_task

pytestmark = pytest.mark.docker

IMAGE = "ubuntu:24.04"


def _task(tmp_path: Path, test_sh: str) -> TaskSpec:
    (tmp_path / "task" / "tests").mkdir(parents=True)
    (tmp_path / "task" / "tests" / "test.sh").write_text(test_sh)
    return TaskSpec(
        name="t", task_dir=tmp_path / "task", instruction="", image=IMAGE,
        cpus=1, memory_mb=512, agent_timeout_s=60, verifier_timeout_s=60,
    )


# 真实的 test.sh 用 pytest 的 ctrf 插件写这个文件，测试真的跑了才有它。
WROTE_CTRF = "echo '{}' > /logs/verifier/ctrf.json\n"


def _verify_after_agent_wrote_reward(tmp_path: Path, test_sh: str, verifier_timeout_s: float = 60):
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("docker not available")

    async def go():
        box = await DockerSandbox.start(IMAGE)
        try:
            # agent 在干活时伪造了一个满分，连 ctrf.json 也伪造了
            await box.exec(
                "mkdir -p /logs/verifier && echo 1 > /logs/verifier/reward.txt && echo '{}' > /logs/verifier/ctrf.json",
                on_data=lambda _: None,
            )
            out = tmp_path / "out"
            out.mkdir()
            return await _verify(replace(_task(tmp_path, test_sh), verifier_timeout_s=verifier_timeout_s), box, out)
        finally:
            await box.remove()

    return asyncio.run(go())


def test_reward_left_by_agent_is_ignored_when_test_script_crashes(tmp_path: Path) -> None:
    # 判分脚本没来得及写分数就崩了（例如 apt 装包时断网）
    assert _verify_after_agent_wrote_reward(tmp_path, "exit 1\n") == (
        None,
        "verifier did not run the tests: /logs/verifier/ctrf.json was not written",
    )


def test_reward_written_by_test_script_is_read(tmp_path: Path) -> None:
    test_sh = WROTE_CTRF + "echo 0 > /logs/verifier/reward.txt\n"
    assert _verify_after_agent_wrote_reward(tmp_path, test_sh) == (0.0, None)


def test_zero_written_without_running_the_tests_is_not_a_score(tmp_path: Path) -> None:
    # qemu-startup / qemu-alpine-ssh：装不上 curl 和 uvx，pytest 没跑，test.sh 照样写了 0 分
    test_sh = "uvx pytest /tests/test_outputs.py\nif [ $? -eq 0 ]; then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n"
    assert _verify_after_agent_wrote_reward(tmp_path, test_sh) == (
        None,
        "verifier did not run the tests: /logs/verifier/ctrf.json was not written",
    )


def test_verifier_timeout_is_reported_as_such(tmp_path: Path) -> None:
    assert _verify_after_agent_wrote_reward(tmp_path, WROTE_CTRF + "sleep 60\n", verifier_timeout_s=1) == (
        None,
        "verifier timed out after 1 seconds",
    )


def test_oracle_timeout_is_scored_like_agent_timeout(tmp_path: Path) -> None:
    # 参考解超时（如 caffe-cifar-10 单核训练 20 分钟没跑完）照常判分，记为 agent_timeout，
    # 和 agent 超时、和 Harbor 一致（Harbor 记 AgentTimeoutError 后仍跑 verifier）。
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("docker not available")
    task = _task(tmp_path, WROTE_CTRF + "echo 0 > /logs/verifier/reward.txt\n")
    (task.task_dir / "solution").mkdir()
    (task.task_dir / "solution" / "solve.sh").write_text("sleep 60\n")
    task = replace(task, agent_timeout_s=2)

    async def run():
        async with SandboxManager() as sandboxes:
            return await run_task(task, tmp_path / "out", model_config=None, cpuset=[0], sandboxes=sandboxes)

    result = asyncio.run(run())
    assert (result.outcome, result.reward) == ("agent_timeout", 0.0)
