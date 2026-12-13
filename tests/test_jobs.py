"""后台作业：作业表、job 工具、作业页脚。

不需要 Docker 的部分用假沙箱；状态查询脚本、等待、停止、僵尸检测都要在真容器里跑（标 docker）。
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from projectb.loop import AfterToolCall
from projectb.sandbox import DockerSandbox
from projectb.tools.bash import create_bash_tool
from projectb.tools.jobs import JobDetails, JobManager, create_footer_hook, create_job_tool
from projectb.types import TextContent, ToolCall, ToolResult

from test_docker_sandbox import docker_available, processes, wait_until

IMAGE = "ubuntu:24.04"


# ---- 不需要 Docker ----


class CountingSandbox:
    def __init__(self) -> None:
        self.internal_calls = 0

    async def run_internal(self, script: str, args: list[str]) -> tuple[int, bytes]:
        self.internal_calls += 1
        raise AssertionError("should not query the container")


def test_footer_does_not_touch_the_container_when_there_are_no_jobs() -> None:
    sandbox = CountingSandbox()
    hook = create_footer_hook(JobManager(sandbox))  # type: ignore[arg-type]
    result = ToolResult(content=[TextContent(text="hi")])
    call = AfterToolCall(tool_call=ToolCall(id="c1", name="bash", arguments={}), result=result, is_error=False)
    assert asyncio.run(hook(call)) is None
    assert sandbox.internal_calls == 0


def test_unknown_ids_and_bad_actions_are_errors_for_the_model() -> None:
    tool = create_job_tool(JobManager(CountingSandbox()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown job id: j3. Known jobs: none"):
        asyncio.run(tool.execute("c", {"action": "kill", "ids": ["j3"]}))
    with pytest.raises(ValueError, match="Invalid action: stop. Use wait, output, or kill"):
        asyncio.run(tool.execute("c", {"action": "stop"}))
    with pytest.raises(ValueError, match="between 0 and 300"):
        asyncio.run(tool.execute("c", {"action": "wait", "timeout": 301}))


def test_wait_with_nothing_running_returns_at_once() -> None:
    tool = create_job_tool(JobManager(CountingSandbox()))  # type: ignore[arg-type]
    result = asyncio.run(tool.execute("c", {"action": "wait"}))
    assert result.content[0].text == "No background jobs to wait for."


# ---- 需要 Docker ----


@pytest.fixture(scope="module")
def box():
    if not docker_available():
        pytest.skip("docker not available")
    sandbox = asyncio.run(DockerSandbox.start(IMAGE))
    yield sandbox
    asyncio.run(sandbox.remove())


class Agent:
    """bash + job + 页脚钩子，和 tbench.py 的接线一样；记录作业事件。"""

    def __init__(self, box: DockerSandbox, soft_timeout: float = 60.0):
        self.events: list[dict[str, Any]] = []
        self.jobs = JobManager(box, emit=self.events.append)
        self.bash = create_bash_tool(box, self.jobs, soft_timeout=soft_timeout)
        self.job = create_job_tool(self.jobs)
        self.hook = create_footer_hook(self.jobs)
        self.calls = 0

    def call(self, tool: str, **args: Any) -> str:
        """执行一次工具调用并过一遍页脚钩子，返回模型看到的文本。"""

        async def go() -> str:
            self.calls += 1
            target = self.bash if tool == "bash" else self.job
            result = await target.execute(f"c{self.calls}", args)
            content = await self.hook(
                AfterToolCall(tool_call=ToolCall(id=f"c{self.calls}", name=tool, arguments=args), result=result, is_error=False)
            )
            return "\n".join(c.text for c in (content or result.content))

        return asyncio.run(go())


def test_background_returns_at_once_and_wait_wakes_up_when_the_job_exits(box: DockerSandbox) -> None:
    agent = Agent(box)
    started = time.monotonic()
    text = agent.call("bash", command="echo begin; sleep 2; echo end; exit 3", background=True)
    assert time.monotonic() - started < 2
    assert text.startswith("Started in the background as job j1")

    started = time.monotonic()
    text = agent.call("job", action="wait", timeout=30)
    waited = time.monotonic() - started
    assert waited < 5  # 作业一结束就返回，不等满 30 秒
    assert text.startswith("j1 exited with code 3 (started ")
    assert "begin\nend" in text
    assert "[background jobs]" not in text  # 已经在 wait 里交代过，不再进页脚
    assert agent.jobs.jobs["j1"].notified
    assert [e["type"] for e in agent.events] == ["job_start", "job_end"]


def test_wait_returns_when_the_first_of_several_jobs_exits(box: DockerSandbox) -> None:
    agent = Agent(box)
    agent.call("bash", command="sleep 30", background=True)
    agent.call("bash", command="sleep 1; echo fast", background=True)
    started = time.monotonic()
    text = agent.call("job", action="wait", ids=["j1", "j2"], timeout=20)
    assert time.monotonic() - started < 5
    assert "j1 still running" in text and "j2 exited with code 0" in text
    agent.call("job", action="kill", ids=["j1"])


def test_wait_timeout_reports_only_new_output(box: DockerSandbox) -> None:
    agent = Agent(box)
    agent.call("bash", command="for i in $(seq 1 100); do echo line$i; sleep 0.1; done", background=True)
    first = agent.call("job", action="wait", timeout=1)
    assert "j1 still running" in first and "New output since last check" in first
    seen = [line for line in first.splitlines() if line.startswith("line")]
    second = agent.call("job", action="wait", timeout=1)
    newer = [line for line in second.splitlines() if line.startswith("line")]
    assert seen and newer and int(newer[0][4:]) > int(seen[-1][4:])
    agent.call("job", action="kill", ids=["j1"])


def test_kill_stops_the_whole_process_group(box: DockerSandbox) -> None:
    agent = Agent(box)
    agent.call("bash", command="sleep 1301 & sleep 1302; wait", background=True)
    assert wait_until(lambda: "sleep 1301" in processes(box))
    text = agent.call("job", action="kill", ids=["j1"])
    assert text.startswith("j1 exited with code 143")  # SIGTERM 就停了
    assert "sleep 1301" not in processes(box) and "sleep 1302" not in processes(box)


def test_soft_timeout_job_is_delivered_once_in_a_footer(box: DockerSandbox) -> None:
    agent = Agent(box, soft_timeout=1)
    text = agent.call("bash", command="echo start; sleep 2; echo finished")
    assert "moved to the background as job j1" in text and text.startswith("start\n")
    assert "[background jobs]" not in text  # 刚开出的作业不进自己这条结果的页脚

    running = agent.call("bash", command="echo other")
    # 页脚和 bash 的状态行一样用空行隔开（_append_status 的约定）
    assert running.startswith("other\n\n\n[background jobs]\nj1 running ")

    time.sleep(2)
    delivered = agent.call("bash", command="echo again")
    assert "[background jobs]\nj1 exited with code 0" in delivered
    assert delivered.rstrip().endswith("finished")  # 只有没看过的输出：start 已经在第一条结果里了
    assert delivered.split("):\n")[-1] == "finished"

    quiet = agent.call("bash", command="echo quiet")
    assert quiet == "quiet\n"  # 交代过一次就不再出现
    notices = [e for e in agent.events if e["type"] == "job_notice"]
    assert [n["delivered"] for n in notices] == [[], ["j1"]]


def test_hard_timeout_after_backgrounding_is_reported(box: DockerSandbox) -> None:
    agent = Agent(box)
    agent.call("bash", command="sleep 1303", background=True, timeout=2)
    text = agent.call("job", action="wait", timeout=10)
    assert text.startswith("j1 was killed at its 2-second timeout")


def test_job_whose_wrapper_was_killed_is_reported_as_gone(box: DockerSandbox) -> None:
    # 模型扫 /proc 杀进程时可能把包装脚本也杀掉：退出码文件不会再写，首进程成了僵尸（1 号进程不回收）。
    agent = Agent(box)
    agent.call("bash", command="sleep 1304", background=True)
    pid = agent.jobs.jobs["j1"].pid
    wrapper = agent.call("bash", command=f"cut -d' ' -f4 /proc/{pid}/stat").split()[0]
    # 杀完之后这条结果的页脚就交代了 j1
    text = agent.call("bash", command=f"kill -KILL {wrapper}; kill -KILL {pid}; sleep 0.5")
    assert "[background jobs]\nj1 is no longer running, exit code unknown" in text
    assert agent.call("job", action="wait") == "No background jobs to wait for."


def test_output_shows_the_tail_of_the_whole_log(box: DockerSandbox) -> None:
    agent = Agent(box)
    agent.call("bash", command="seq 1 500", background=True)
    agent.call("job", action="wait", timeout=10)
    text = agent.call("job", action="output", ids=["j1"], lines=3)
    assert text.endswith("Last lines of its output (full log: " + agent.jobs.jobs["j1"].log_path + "):\n498\n499\n500")


def test_job_details_name_the_reported_jobs(box: DockerSandbox) -> None:
    agent = Agent(box)
    agent.call("bash", command="true", background=True)
    result = asyncio.run(agent.job.execute("x", {"action": "wait", "timeout": 5}))
    assert isinstance(result.details, JobDetails) and result.details.job_ids == ["j1"] and result.details.waited_s is not None
