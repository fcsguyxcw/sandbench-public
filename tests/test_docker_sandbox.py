"""需要本机 Docker 的集成测试：沙箱执行、超时终止，以及 docker exec 的那个坑。

进程是否还活着用 `docker top`（在宿主机上对容器跑 ps）检查，不依赖镜像里装没装 procps。
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import time

import pytest

import projectb.sandbox as sandbox_module
from projectb.sandbox import CommandBackgrounded, CommandTimeout, DockerSandbox, ExecResult, SandboxError, probe
from projectb.tools.bash import create_bash_tool
from projectb.tools.jobs import JobManager

pytestmark = pytest.mark.docker

IMAGE = "ubuntu:24.04"


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


@pytest.fixture(scope="module")
def sandbox():
    if not docker_available():
        pytest.skip("docker not available")
    box = asyncio.run(DockerSandbox.start(IMAGE))
    yield box
    asyncio.run(box.remove())


def processes(box: DockerSandbox) -> str:
    return subprocess.run(
        ["docker", "top", box.container_id, "-eo", "pid,pgid,args"], capture_output=True, text=True, check=True
    ).stdout


def wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.2)
    return False


def capture(
    box: DockerSandbox, command: str, timeout: float | None = None, soft_timeout: float | None = None
) -> tuple[int, str]:
    chunks: list[bytes] = []
    result = asyncio.run(box.exec(command, on_data=chunks.append, timeout=timeout, soft_timeout=soft_timeout))
    return result.exit_code, b"".join(chunks).decode()


def test_ip_address_on_the_default_bridge(sandbox: DockerSandbox) -> None:
    # 开跑前的容器互访预检要拿对方容器的地址（harness.check_host_isolation）。Docker 29 去掉了顶层的
    # .NetworkSettings.IPAddress，旧写法直接报 "map has no entry for key"，预检崩掉、批次开不了跑（12-09 云上发现）。
    address = asyncio.run(sandbox.ip_address())
    assert address.count(".") == 3 and all(part.isdigit() for part in address.split("."))


def test_exit_code_and_merged_output(sandbox: DockerSandbox) -> None:
    rc, out = capture(sandbox, "echo out; echo err >&2; exit 3")
    assert rc == 3
    assert out == "out\nerr\n"


@pytest.mark.parametrize("exit_code", [0, 3])
def test_fast_command_finishing_during_job_setup_keeps_stderr_clean(
    sandbox: DockerSandbox, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    # 放大关闭作业控制前的调度窗口，让没有同步保护的短命令先退出。
    anchor = 'pid=$!\nwpid='
    wrapper = sandbox_module._WRAPPER
    assert wrapper.count(anchor) == 1
    delay = """
for ((i = 0; i < 25; i++)); do
  if ! kill -0 "$pid" 2>/dev/null; then break; fi
  sleep 0.01
done
"""
    monkeypatch.setattr(sandbox_module, "_WRAPPER", wrapper.replace(anchor, f"pid=$!\n{delay}wpid="))
    assert capture(sandbox, f"echo finished; exit {exit_code}", timeout=2) == (exit_code, "finished\n")


def test_stdin_is_closed(sandbox: DockerSandbox) -> None:
    rc, out = capture(sandbox, "cat; echo after")
    assert (rc, out) == (0, "after\n")


def test_signal_exit_code_is_128_plus_signal(sandbox: DockerSandbox) -> None:
    rc, _ = capture(sandbox, "kill -TERM $$")
    assert rc == 128 + 15


def test_write_file_roundtrip(sandbox: DockerSandbox) -> None:
    data = "第一行\n$HOME 'quotes' \"double\"\n".encode()
    asyncio.run(sandbox.write_file("/tmp/x/y/file.txt", data))
    assert asyncio.run(sandbox.read_file("/tmp/x/y/file.txt")) == data


def test_killing_the_docker_exec_client_does_not_kill_the_command(sandbox: DockerSandbox) -> None:
    """这就是为什么超时不能靠杀客户端：命令在容器里，由 dockerd 管，客户端只是一个连接。"""
    client = subprocess.Popen(["docker", "exec", sandbox.container_id, "sleep", "1234"])
    try:
        assert wait_until(lambda: "sleep 1234" in processes(sandbox))
        client.kill()
        client.wait()
        time.sleep(1)
        assert "sleep 1234" in processes(sandbox)  # 客户端死了，进程还活着
    finally:
        subprocess.run(["docker", "exec", sandbox.container_id, "pkill", "-f", "sleep 1234"], capture_output=True)


def test_timeout_kills_the_whole_process_group_inside_the_container(sandbox: DockerSandbox) -> None:
    started = time.monotonic()
    with pytest.raises(CommandTimeout):
        # 前台一个、后台一个，外加一个子 shell：都在同一个进程组里
        capture(sandbox, "sleep 1235 & bash -c 'sleep 1236' & sleep 1237; echo never", timeout=2)
    elapsed = time.monotonic() - started
    assert elapsed < 10
    ps = processes(sandbox)
    assert "sleep 123" not in ps, ps
    # 被杀命令的 pid 文件也清理了：只剩正在执行的这条 ls 自己的 pid 文件
    rc, out = capture(sandbox, "ls /tmp/.cmd/*.pid | wc -l")
    assert out.strip() == "1"


def test_cancellation_also_kills_the_command(sandbox: DockerSandbox) -> None:
    """整题超时时调用方取消协程，命令同样要在容器里被杀掉。"""

    async def go() -> None:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(2):
                await sandbox.exec("sleep 1238", on_data=lambda _: None)

    asyncio.run(go())
    assert "sleep 1238" not in processes(sandbox)


def test_bash_tool_timeout_through_docker(sandbox: DockerSandbox) -> None:
    tool = create_bash_tool(sandbox, JobManager(sandbox))
    with pytest.raises(RuntimeError) as info:
        asyncio.run(tool.execute("id", {"command": "echo started; sleep 1239", "timeout": 1}))
    assert str(info.value) == "started\n\n\nCommand timed out after 1 seconds"
    assert "sleep 1239" not in processes(sandbox)


def test_bash_tool_full_output_file_is_readable_inside_container(sandbox: DockerSandbox) -> None:
    tool = create_bash_tool(sandbox, JobManager(sandbox))
    result = asyncio.run(tool.execute("id", {"command": "seq 1 3000"}))
    path = result.details.full_output_path
    rc, out = capture(sandbox, f"wc -l < {path}; head -1 {path}")
    assert out == "3000\n1\n"


def test_command_text_is_not_in_any_process_cmdline(sandbox: DockerSandbox) -> None:
    """v1 里模型扫 /proc/*/cmdline 杀进程，命令原文在包装进程的 argv 里，连包装进程一起杀了。"""
    # 注释里的标记只会出现在命令原文里；命令转入后台后从宿主机看容器里所有进程的参数
    with pytest.raises(CommandBackgrounded):
        capture(sandbox, "sleep 4 # marker_1240", soft_timeout=0.5)
    ps = processes(sandbox)
    assert "sleep 4" in ps
    assert "marker_1240" not in ps, ps


def test_background_process_started_by_a_command_does_not_hold_the_command_open(sandbox: DockerSandbox) -> None:
    """命令的输出写进文件而不是管道：它 & 起来的后台进程不会让这次调用一直等着（pi bash.ts:418-422 那种情况）。"""
    started = time.monotonic()
    rc, out = capture(sandbox, "sleep 1241 & echo started")
    assert (rc, out) == (0, "started\n")
    assert time.monotonic() - started < 5
    assert "sleep 1241" in processes(sandbox)
    subprocess.run(["docker", "exec", sandbox.container_id, "pkill", "-f", "sleep 1241"], capture_output=True)


def test_short_commands_are_not_slowed_down_by_following_the_log(sandbox: DockerSandbox) -> None:
    capture(sandbox, "true")  # 预热
    started = time.monotonic()
    for _ in range(5):
        capture(sandbox, "echo hi")
    assert (time.monotonic() - started) / 5 < 1.0


def test_soft_timeout_moves_the_command_to_the_background(sandbox: DockerSandbox) -> None:
    chunks: list[bytes] = []
    started = time.monotonic()
    with pytest.raises(CommandBackgrounded) as info:
        asyncio.run(sandbox.exec("echo begin; sleep 3; echo end; exit 7", on_data=chunks.append, soft_timeout=1))
    bg = info.value
    assert 1 <= time.monotonic() - started < 5
    assert b"".join(chunks) == b"begin\n"  # 断开前收到的输出
    assert "sleep 3" in processes(sandbox)  # 断开客户端，命令还在容器里跑
    # 跑完后日志里有全部输出，退出码文件写的是命令自己的退出码
    assert wait_until(lambda: capture(sandbox, f"cat {bg.exit_code_path} 2>/dev/null")[1] == "7\n")
    assert capture(sandbox, f"cat {bg.output_path}")[1] == "begin\nend\n"


def test_hard_timeout_still_applies_after_the_command_went_to_the_background(sandbox: DockerSandbox) -> None:
    with pytest.raises(CommandBackgrounded) as info:
        asyncio.run(sandbox.exec("sleep 1242", on_data=lambda _: None, timeout=3, soft_timeout=1))
    assert "sleep 1242" in processes(sandbox)
    assert wait_until(lambda: "sleep 1242" not in processes(sandbox), timeout=10)
    assert capture(sandbox, f"cat {info.value.exit_code_path}")[1] == f"{128 + 9}\n"


def test_soft_timeout_does_not_apply_when_the_hard_timeout_is_shorter(sandbox: DockerSandbox) -> None:
    with pytest.raises(CommandTimeout):
        capture(sandbox, "sleep 1243", timeout=1, soft_timeout=5)
    assert "sleep 1243" not in processes(sandbox)


def test_cpuset_limits_what_nproc_reports() -> None:
    """--cpus 只限配额，nproc 仍报 docker 的全部核；绑核后 nproc 只报分到的核。"""
    if not docker_available():
        pytest.skip("docker not available")

    async def go() -> str:
        box = await DockerSandbox.start(IMAGE, cpuset=[0, 1])
        try:
            chunks: list[bytes] = []
            await box.exec("nproc", on_data=chunks.append)
            return b"".join(chunks).decode()
        finally:
            await box.remove()

    assert asyncio.run(go()) == "2\n"


def test_no_harness_name_is_visible_inside_the_container(sandbox: DockerSandbox) -> None:
    """v1 的 agent 从 /tmp/.projectb 和进程名 projectb-exec 认出了 harness。"""
    rc, out = capture(sandbox, "ls -a /tmp; cat /proc/*/cmdline 2>/dev/null | tr '\\0' ' '")
    assert "projectb" not in out


class _ScriptedBox:
    """按目标返回预设的 (退出码, 输出)，测 probe 的判定，不依赖真实网络。"""

    def __init__(self, replies: dict[str, tuple[int, str]]):
        self.replies = replies

    async def exec(self, command: str, *, on_data, timeout=None, soft_timeout=None) -> ExecResult:
        target = command.split("/dev/tcp/")[1].split("'")[0]
        rc, out = self.replies[target]
        on_data(out.encode())
        return ExecResult(exit_code=rc, output_path="/tmp/.cmd/x.log")


@pytest.mark.parametrize(
    ("reply", "reached"),
    [
        ((0, ""), True),  # 连上了
        ((1, "bash: connect: Connection refused\n"), True),  # 包到了宿主机，被 RST
        ((124, ""), False),  # 被 DROP，等到超时
        ((1, "bash: connect: No route to host\n"), False),  # 这台机器上没有这个地址
    ],
)
def test_probe_counts_connect_and_refused_as_reachable(reply: tuple[int, str], reached: bool) -> None:
    box = _ScriptedBox({"10.0.0.1/22": reply})
    assert asyncio.run(probe(box, [("10.0.0.1", 22)])) == (["10.0.0.1:22"] if reached else [])


def test_docker_exec_failing_at_once_reports_dockers_own_error() -> None:
    """回归：命令先写进 stdin 再等结果，docker exec 立刻失败时写 stdin 抛 BrokenPipe，吞掉了 docker 的报错。"""
    if not docker_available():
        pytest.skip("docker not available")
    box = DockerSandbox("no-such-container-1244")
    with pytest.raises(SandboxError, match="No such container"):
        asyncio.run(box.exec("x" * 4_000_000, on_data=lambda _: None))  # 大到写不进管道缓冲
