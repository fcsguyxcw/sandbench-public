"""bash 工具：经沙箱执行接口运行命令。

对应 pi `coding-agent/src/core/tools/bash.ts`（工具本体）和 `output-accumulator.ts`（输出累积）。
参数、描述文案、截断提示、报错文案都照 pi。

相对 pi 的差异：
- 命令跑在沙箱里，“完整输出”文件就是沙箱为每条命令写的日志（sandbox.py 的 /tmp/.cmd/<id>.log），模型能用 bash 去读它。
  pi 只在超限后才把输出写进宿主机的临时文件（/tmp/pi-bash-*.log），所以也没有 pi 的“Could not save the full output”这条路径。
- 软超时（SOFT_TIMEOUT_S）：命令跑过 60 秒还没结束就转入后台，登记成作业（jobs.py），返回已有输出和作业号。
  也可以用 `background: true` 一开始就放到后台。pi 没有这两个机制，依据见 sandbox.py 文件头、jobs.py 文件头和
  内部实验记录 第 2 步 12-04 / 12-07 的记录。模型给的 timeout 仍是硬超时，到点杀掉，转入后台后照样有效。
- 发给模型的输出里，每行只保留最后一个 \r 之后的内容（进度条只剩最后一帧），日志文件保留原样。pi 只在界面渲染时
  去掉 \r（render-utils.ts:50），发给模型的不处理；v1 里 29 次结果被进度条灌进几十 KB（path-tracing 两题 6 条轨迹全中）。
- 整题被取消时，把已收到的输出挂在 CancelledError 上（partial_output），loop 写进轨迹，便于事后看被打断的命令跑到了哪。
- 不注入 PI_* 环境变量，也不发 tool_execution_update（没有界面）。
"""

from __future__ import annotations

import asyncio
import codecs
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..sandbox import CommandBackgrounded, CommandTimeout, Sandbox
from ..types import AgentTool, TextContent, ToolResult
from .truncate import DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, TruncationResult, format_size, truncate_tail

if TYPE_CHECKING:
    from .jobs import JobManager

MAX_TIMEOUT_MS = 2_147_483_647

# 命令阻塞超过这么久就转入后台（2026-12-04 定）。v1 两轮基线 6 批里超过 60 秒的命令占 2.1%，
# 超出 60 秒的部分合计约 1.9 万秒；60 秒时已经能看出下载速度不对、实验跑不完。
# v3 讨论过降到 20 秒，没降（12-07）：v2 每批 72–83 条命令落在 20–60 秒，下一条命令几乎都要用它的结果，
# 降下来只会每条多一轮。
SOFT_TIMEOUT_S = 60.0
MAX_TIMEOUT_SECONDS = MAX_TIMEOUT_MS / 1000

BASH_DESCRIPTION = (
    "Execute a bash command in the current working directory. Returns stdout and stderr. "
    f"Output is truncated to last {DEFAULT_MAX_LINES} lines or {DEFAULT_MAX_BYTES // 1024}KB (whichever is hit first). "
    "If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds."
)

# 系统提示里的一行介绍（bash.ts:44-47）。PI_* 环境变量那条指引随环境变量一起不移植。
BASH_PROMPT_SNIPPET = "Execute bash commands (ls, grep, find, etc.)"

BASH_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "command": {"type": "string", "description": "Shell command to execute"},
        "timeout": {"type": "number", "description": "Timeout in seconds (optional, no default timeout)"},
        "background": {
            "type": "boolean",
            "description": (
                "Run the command in the background and return a job id right away (optional, default false). "
                "Use it for long-running commands such as builds, installs, training, or servers; "
                "manage the job with the job tool"
            ),
        },
    },
    "required": ["command"],
}


def _format_seconds(value: float) -> str:
    """JS 的数字转字符串：整数不带小数点。报错文案要和 pi 一致。"""
    return str(int(value)) if float(value).is_integer() else repr(value)


def resolve_timeout(timeout: float | None) -> float | None:
    """bash.ts:26-37。"""
    if timeout is None:
        return None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid timeout: must be a finite number of seconds")
    if timeout * 1000 > MAX_TIMEOUT_MS:
        raise ValueError(f"Invalid timeout: maximum is {_format_seconds(MAX_TIMEOUT_SECONDS)} seconds")
    return timeout


class OutputAccumulator:
    """边收边算总行数/总字节，只在内存里留一段滚动的尾部（output-accumulator.ts 的简化版）。完整原始输出在沙箱的日志里。

    和 pi 不同，收到的输出先折叠 \r（见文件头）：每行只保留最后一段非空的“帧”，\r\n 当作普通换行。
    行数、字节数、截断判断和滚动窗口都按折叠后的文本算，否则几十 KB 的进度条折叠后只剩一行，
    却仍被报成“截断”，还会把前面的正常输出挤出窗口。换行数不受折叠影响，所以截断提示里的行号和日志文件一致。
    """

    def __init__(self, max_lines: int = DEFAULT_MAX_LINES, max_bytes: int = DEFAULT_MAX_BYTES):
        self.max_lines = max_lines
        self.max_bytes = max_bytes
        self._max_rolling_bytes = max(max_bytes * 2, 1)
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._tail = ""  # 已结束的行（折叠后），只留滚动的一段
        self._tail_bytes = 0
        self._done_bytes = 0  # 已结束的行（折叠后，含换行符）的总字节
        self._completed_lines = 0
        # 还没结束的那一行：当前帧（最后一个 \r 之后），以及它之前最后一个非空的帧。
        # 只留每帧的末尾一段，真实长度另外记。
        self._frame = ""
        self._frame_bytes = 0
        self._prev_frame = ""
        self._prev_frame_bytes = 0
        self._last_nonblank_line_bytes = 0  # 已结束的行里，最后一条有内容的行的字节数（不含换行）

    def _open_line(self) -> tuple[str, int]:
        if self._frame_bytes:
            return self._frame, self._frame_bytes
        return self._prev_frame, self._prev_frame_bytes

    @property
    def total_bytes(self) -> int:
        return self._done_bytes + self._open_line()[1]

    @property
    def total_lines(self) -> int:
        return self._completed_lines + (1 if self._open_line()[1] else 0)

    @property
    def last_nonblank_line_bytes(self) -> int:
        """最后一条有内容的行的字节数：truncate_tail 截断时取末尾的就是这一行（它后面只能有空行）。

        偏离 pi：pi 用 output-accumulator.ts:160 的 getLastLineBytes（最后一个换行之后那段的长度）填
        bash.ts:386 的 "(line is ...)"，输出以换行结尾时那段为空，提示写成 "(line is 0B)"（v3 出现过 2 次）。
        有没有内容按保留下来的末尾一段判断，超长行只留了末尾。
        """
        line, nbytes = self._open_line()
        return nbytes if line.strip() else self._last_nonblank_line_bytes

    def append(self, data: bytes) -> None:
        self._append_text(self._decoder.decode(data))

    def finish(self) -> None:
        self._append_text(self._decoder.decode(b"", final=True))

    def _append_text(self, text: str) -> None:
        start = 0
        while True:
            newline = text.find("\n", start)
            self._feed_frames(text[start:] if newline == -1 else text[start:newline])
            if newline == -1:
                return
            line, nbytes = self._open_line()
            if line.strip():
                self._last_nonblank_line_bytes = nbytes
            self._push_line(line + "\n", nbytes + 1)
            self._frame, self._frame_bytes, self._prev_frame, self._prev_frame_bytes = "", 0, "", 0
            start = newline + 1

    def _feed_frames(self, segment: str) -> None:
        parts = segment.split("\r")
        self._extend_frame(parts[0])
        for part in parts[1:]:
            if self._frame_bytes:
                self._prev_frame, self._prev_frame_bytes = self._frame, self._frame_bytes
            self._frame, self._frame_bytes = "", 0
            self._extend_frame(part)

    def _extend_frame(self, text: str) -> None:
        if not text:
            return
        self._frame += text
        self._frame_bytes += len(text.encode("utf-8"))
        self._frame = _keep_last_bytes(self._frame, self._max_rolling_bytes)

    def _push_line(self, line: str, nbytes: int) -> None:
        self._done_bytes += nbytes
        self._completed_lines += 1
        self._tail += line
        self._tail_bytes += len(line.encode("utf-8"))
        if self._tail_bytes > self._max_rolling_bytes * 2:
            self._tail = _keep_last_bytes(self._tail, self._max_rolling_bytes, force=True)
            self._tail_bytes = len(self._tail.encode("utf-8"))

    def snapshot(self) -> TruncationResult:
        """output-accumulator.ts 的 snapshot：对尾部做 truncate_tail，总量用累计值。"""
        tail = truncate_tail(self._tail + self._open_line()[0], self.max_lines, self.max_bytes)
        truncated = self.total_lines > self.max_lines or self.total_bytes > self.max_bytes
        truncated_by = None
        if truncated:
            truncated_by = tail.truncated_by or ("bytes" if self.total_bytes > self.max_bytes else "lines")
        tail.truncated = truncated
        tail.truncated_by = truncated_by
        tail.total_lines = self.total_lines
        tail.total_bytes = self.total_bytes
        return tail


def _keep_last_bytes(text: str, limit: int, force: bool = False) -> str:
    """超过 2 × limit 字节（force 时直接）就只留末尾 limit 字节，切点挪到 UTF-8 字符边界。"""
    data = text.encode("utf-8")
    if len(data) <= (limit if force else limit * 2):
        return text
    return data[-limit:].decode("utf-8", errors="ignore")


@dataclass(kw_only=True)
class BashDetails:
    truncation: TruncationResult | None = None
    full_output_path: str | None = None
    background_pid: int | None = None
    job_id: str | None = None


def create_bash_tool(sandbox: Sandbox, jobs: "JobManager", soft_timeout: float = SOFT_TIMEOUT_S) -> AgentTool:
    async def execute(_tool_call_id: str, args: dict[str, Any]) -> ToolResult:
        command: str = args["command"]
        timeout = resolve_timeout(args.get("timeout"))
        background = bool(args.get("background", False))
        output = OutputAccumulator()
        raw_bytes = 0

        def on_data(data: bytes) -> None:
            nonlocal raw_bytes
            raw_bytes += len(data)
            output.append(data)

        try:
            result = await sandbox.exec(
                command, on_data=on_data, timeout=timeout, soft_timeout=0.0 if background else soft_timeout
            )
        except CommandTimeout as error:
            text, _ = _format_output(output, error.output_path, empty_text="")
            raise RuntimeError(
                _append_status(text, f"Command timed out after {_format_seconds(timeout or 0)} seconds")
            ) from None
        except CommandBackgrounded as bg:
            job = jobs.register(
                pid=bg.pid, exec_id=bg.exec_id, command=command, seconds=bg.seconds, seen_bytes=raw_bytes, hard_timeout=timeout
            )
            text, details = _format_output(output, bg.output_path, empty_text="")
            details = details or BashDetails()
            details.background_pid = bg.pid
            details.job_id = job.id
            status = _background_status(job.id, bg, timeout, requested=background)
            return ToolResult(content=[TextContent(text=_append_status(text, status))], details=details)
        except asyncio.CancelledError as cancel:
            # 整题超时：不改变取消本身，只把已收到的输出带给 loop 写进轨迹。
            cancel.partial_output = _format_output(output, None, empty_text="")[0]  # type: ignore[attr-defined]
            raise

        text, details = _format_output(output, result.output_path)
        if result.exit_code != 0:
            return ToolResult(
                content=[TextContent(text=_append_status(text, f"Command exited with code {result.exit_code}"))],
                details=details,
                is_error=True,
            )
        return ToolResult(content=[TextContent(text=text)], details=details)

    return AgentTool(name="bash", description=BASH_DESCRIPTION, parameters=BASH_PARAMETERS, execute=execute)


def _background_status(job_id: str, bg: CommandBackgrounded, timeout: float | None, *, requested: bool) -> str:
    if requested:
        head = f"Started in the background as job {job_id} (process group {bg.pid})."
    else:
        head = (
            f"Command is still running after {_format_seconds(round(bg.seconds))} seconds, so it was moved to the "
            f"background as job {job_id} (process group {bg.pid})."
        )
    lines = [
        f"{head} Its output goes to {bg.output_path}.",
        "Use the job tool to wait for it, see its output, or stop it. When it finishes, its exit code and last lines "
        "are reported at the end of a later tool result.",
    ]
    if timeout is not None:
        lines.append(f"It will be killed when its {_format_seconds(timeout)}-second timeout is reached.")
    return "\n".join(lines)


def _append_status(text: str, status: str) -> str:
    """bash.ts:396。"""
    return f"{text}\n\n{status}" if text else status


def _format_output(
    output: OutputAccumulator, full_output_path: str | None, empty_text: str = "(no output)"
) -> tuple[str, BashDetails | None]:
    """bash.ts:371-394：截断后的输出 + 可执行的截断提示。"""
    output.finish()
    truncation = output.snapshot()
    text = truncation.content or empty_text
    if not truncation.truncated:
        return text, None

    details = BashDetails(truncation=truncation, full_output_path=full_output_path)
    full_output = f"Full output: {full_output_path}" if full_output_path else "Full output was not kept"

    start_line = truncation.total_lines - truncation.output_lines + 1
    end_line = truncation.total_lines
    if truncation.last_line_partial:
        text += (
            f"\n\n[Showing last {format_size(truncation.output_bytes)} of line {start_line} "
            f"(line is {format_size(output.last_nonblank_line_bytes)}). {full_output}]"
        )
    elif truncation.truncated_by == "lines":
        text += f"\n\n[Showing lines {start_line}-{end_line} of {truncation.total_lines}. {full_output}]"
    else:
        text += (
            f"\n\n[Showing lines {start_line}-{end_line} of {truncation.total_lines} "
            f"({format_size(DEFAULT_MAX_BYTES)} limit). {full_output}]"
        )
    return text, details
