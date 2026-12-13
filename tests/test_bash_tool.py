"""bash 工具的输出格式、截断提示、退出码、超时文案。用假沙箱，不需要 Docker。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from projectb.sandbox import CommandBackgrounded, CommandTimeout, ExecResult
from projectb.tools.bash import OutputAccumulator, create_bash_tool
from projectb.tools.jobs import JobManager

LOG = "/tmp/.cmd/0123456789abcdef.log"


class FakeSandbox:
    def __init__(
        self, output: bytes = b"", exit_code: int = 0, timeout: bool = False, background: bool = False, hang: bool = False
    ):
        self.output = output
        self.exit_code = exit_code
        self.timeout = timeout
        self.background = background
        self.hang = hang
        self.exec_calls: list[tuple[str, float | None, float | None]] = []

    async def exec(self, command: str, *, on_data, timeout: float | None = None, soft_timeout: float | None = None):
        self.exec_calls.append((command, timeout, soft_timeout))
        # 分块送出，覆盖累积器跨块拼接（包括把一个多字节字符切开）
        for i in range(0, len(self.output), 7):
            on_data(self.output[i : i + 7])
        if self.timeout:
            raise CommandTimeout(LOG)
        if self.background:
            raise CommandBackgrounded(
                pid=4242, exec_id="0123456789abcdef", output_path=LOG, exit_code_path=LOG[:-4] + ".rc",
                seconds=0.12 if soft_timeout == 0 else 60.03,
            )
        if self.hang:
            await asyncio.sleep(3600)
        return ExecResult(exit_code=self.exit_code, output_path=LOG)


def run(sandbox: FakeSandbox, jobs: JobManager | None = None, **args: Any):
    tool = create_bash_tool(sandbox, jobs or JobManager(sandbox))  # type: ignore[arg-type]
    return asyncio.run(tool.execute("id", args))


def test_plain_output() -> None:
    result = run(FakeSandbox(b"hello\n"), command="echo hello")
    assert result.content[0].text == "hello\n"
    assert not result.is_error and result.details is None


def test_empty_output() -> None:
    assert run(FakeSandbox(b""), command="true").content[0].text == "(no output)"


def test_nonzero_exit_is_error_result_not_exception() -> None:
    result = run(FakeSandbox(b"oops\n", exit_code=2), command="false")
    assert result.is_error
    assert result.content[0].text == "oops\n\n\nCommand exited with code 2"


def test_nonzero_exit_without_output() -> None:
    # pi 先把空输出换成 "(no output)" 再追加状态（bash.ts:428-450）
    result = run(FakeSandbox(b"", exit_code=1), command="false")
    assert result.content[0].text == "(no output)\n\nCommand exited with code 1"


def test_timeout_raises_with_partial_output() -> None:
    with pytest.raises(RuntimeError) as info:
        run(FakeSandbox(b"working...\n", timeout=True), command="sleep 100", timeout=5)
    assert str(info.value) == "working...\n\n\nCommand timed out after 5 seconds"


def test_timeout_is_passed_to_sandbox_and_none_by_default() -> None:
    sandbox = FakeSandbox(b"")
    run(sandbox, command="a")
    run(sandbox, command="b", timeout=2.5)
    # 软超时总是 60 秒，硬超时只在模型给了 timeout 时才有
    assert sandbox.exec_calls == [("a", None, 60.0), ("b", 2.5, 60.0)]


@pytest.mark.parametrize("bad", [0, -1, float("inf")])
def test_invalid_timeout(bad: float) -> None:
    with pytest.raises(ValueError, match="Invalid timeout: must be a finite number of seconds"):
        run(FakeSandbox(), command="x", timeout=bad)


def test_line_truncation_keeps_tail_and_points_to_the_command_log() -> None:
    output = "".join(f"line {i}\n" for i in range(1, 3001)).encode()
    result = run(FakeSandbox(output), command="seq")
    text = result.content[0].text
    assert text.startswith("line 1001\n")
    assert text.endswith(f"line 3000\n\n[Showing lines 1001-3000 of 3000. Full output: {LOG}]")
    assert result.details.truncation.truncated_by == "lines"
    assert result.details.full_output_path == LOG


def test_byte_truncation_message() -> None:
    output = ("x" * 1000 + "\n").encode() * 100  # 100 行，约 100KB
    text = run(FakeSandbox(output), command="big").content[0].text
    # 最后一行 1000 字节，往前每行再加 1001 字节（含换行）：1000 + 50 × 1001 = 51050 ≤ 51200，共 51 行
    assert text.endswith(f"[Showing lines 50-100 of 100 (50.0KB limit). Full output: {LOG}]")


def test_partial_last_line_message() -> None:
    output = ("é" * 40000).encode()  # 单行 80000 字节，没有换行
    text = run(FakeSandbox(output), command="blob").content[0].text
    assert text.endswith(f"\n\n[Showing last 50.0KB of line 1 (line is 78.1KB). Full output: {LOG}]")


def test_partial_last_line_with_trailing_newline_reports_actual_size() -> None:
    # 回归：超长行以 \n 结尾时，照 pi 取的是换行之后那段（空串），提示写成 "(line is 0B)"
    output = b"header\n" + ("é" * 40000).encode() + b"\n"
    text = run(FakeSandbox(output), command="blob").content[0].text
    assert text.endswith(f"\n\n[Showing last 50.0KB of line 2 (line is 78.1KB). Full output: {LOG}]")


def test_partial_last_line_followed_by_blank_lines_reports_actual_size() -> None:
    # 回归：超长行后面跟着空行时，truncate_tail 截断的是最后一条非空行，提示应报该行大小
    output = b"header\n" + ("x" * 60000).encode() + b"\n\n"
    text = run(FakeSandbox(output), command="blob").content[0].text
    assert f"of line 2 (line is 58.6KB). Full output: {LOG}]" in text


def test_still_running_command_becomes_a_job() -> None:
    sandbox = FakeSandbox(b"downloading 12%\n", background=True)
    jobs = JobManager(sandbox)  # type: ignore[arg-type]
    result = run(sandbox, jobs, command="curl -O big", timeout=600)
    assert not result.is_error
    assert result.details.background_pid == 4242 and result.details.job_id == "j1"
    assert result.content[0].text == (
        "downloading 12%\n\n\n"
        "Command is still running after 60 seconds, so it was moved to the background as job j1 (process group 4242). "
        f"Its output goes to {LOG}.\n"
        "Use the job tool to wait for it, see its output, or stop it. When it finishes, its exit code and last lines "
        "are reported at the end of a later tool result.\n"
        "It will be killed when its 600-second timeout is reached."
    )
    job = jobs.jobs["j1"]
    assert (job.pid, job.log_path, job.rc_path, job.timedout_path) == (
        4242, LOG, "/tmp/.cmd/0123456789abcdef.rc", "/tmp/.cmd/0123456789abcdef.timedout"
    )
    assert job.seen_bytes == len(b"downloading 12%\n")  # 已经显示过的输出不再当成新输出
    assert job.hard_timeout == 600 and job.state == "running" and not job.notified


def test_still_running_without_output_has_only_the_status() -> None:
    text = run(FakeSandbox(b"", background=True), command="sleep 100").content[0].text
    assert text.startswith("Command is still running after 60 seconds")
    assert "timeout is reached" not in text


def test_background_flag_starts_a_job_right_away() -> None:
    sandbox = FakeSandbox(b"", background=True)
    result = run(sandbox, command="make", background=True)
    assert sandbox.exec_calls == [("make", None, 0.0)]  # 软超时 0：拿到 pid 就返回
    assert result.content[0].text.startswith(
        f"Started in the background as job j1 (process group 4242). Its output goes to {LOG}.\n"
    )


def test_progress_bars_keep_only_their_last_frame() -> None:
    output = b"Rendering\nProgress: 1%\rProgress: 50%\rProgress: 100%\nRendering complete\r\n"
    assert run(FakeSandbox(output), command="./orig").content[0].text == "Rendering\nProgress: 100%\nRendering complete\n"


def test_collapsing_keeps_the_line_count_of_the_raw_output() -> None:
    raw = "a\r\nb 1%\rb 2%\r\nc\r\r\nd"
    acc = OutputAccumulator()
    acc.append(raw.encode())
    acc.finish()
    snap = acc.snapshot()
    assert snap.content == "a\nb 2%\nc\nd"
    assert snap.total_lines == raw.count("\n") + 1  # 和日志文件的行数一致，截断提示里的行号才对得上
    assert acc.last_nonblank_line_bytes == 1


def test_cancellation_carries_the_output_received_so_far() -> None:
    sandbox = FakeSandbox(b"step 1 done\n", hang=True)
    tool = create_bash_tool(sandbox, JobManager(sandbox))  # type: ignore[arg-type]

    async def go() -> None:
        task = asyncio.create_task(tool.execute("id", {"command": "long"}))
        await asyncio.sleep(0.05)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError) as info:
        asyncio.run(go())
    assert info.value.partial_output == "step 1 done\n"


def test_progress_bar_longer_than_the_limit_is_not_reported_as_truncated() -> None:
    # 回归：截断按原始字节判，60KB 的 \r 进度条折叠成两行后仍报“截断”
    frames = "".join(f"\rProgress: {i / 10:.1f}%" for i in range(4000)).encode()  # 约 70KB，没有换行
    text = run(FakeSandbox(b"Rendering\n" + frames + b"\nRendering complete\n"), command="./orig").content[0].text
    assert text == "Rendering\nProgress: 399.9%\nRendering complete\n"


def test_long_progress_bar_does_not_push_earlier_lines_out_of_the_window() -> None:
    # 回归：滚动窗口按原始字节裁剪，超长进度条把前面的正常输出挤掉
    frames = "".join(f"\r{i:08d}" for i in range(30000)).encode()  # 约 270KB
    text = run(FakeSandbox(b"header line\n" + frames + b"\n"), command="x").content[0].text
    assert text == "header line\n00029999\n"


def test_progress_bar_split_across_chunks_with_crlf() -> None:
    # \r 和 \n 落在不同的块里（FakeSandbox 每 7 字节一块）
    text = run(FakeSandbox(b"ab 10%\rab 100%\r\nnext\r\n"), command="x").content[0].text
    assert text == "ab 100%\nnext\n"
