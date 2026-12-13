"""后台作业：作业表、`job` 工具、工具结果末尾的作业页脚。

pi 没有这一块（pi 的命令一直阻塞到结束或超时）。参照的是 Claude Code 的后台 bash：命令可以放到后台，
另有工具读输出、停止；后台命令结束时，在之后的工具结果里自动告诉模型。

依据（内部实验记录 第 2 步 12-07 的 v3 决定）：v2 的软超时把长命令转入后台后，只给了 `tail --pid` / `kill` 的命令，
模型大多用固定时长的 `sleep N` 等它（v2 每批 48–70 次、1,250–1,800 秒），为等后台命令共花了 177 轮；
还有 28 次等待命令本身又被软超时转入后台。所以：
- `job wait` 在任一目标作业退出时立刻返回，有自己的超时（默认 30 秒、最多 300 秒），不受软超时影响；
- 作业结束后，下一条工具结果末尾自动附上退出码和输出末尾（页脚），模型不用再专门去查；
- 运行中的作业在每条工具结果末尾占一行，报运行时间和没看过的新输出有多少。

作业表只在宿主机记账，命令怎么跑、日志和退出码文件都沿用沙箱的包装脚本（sandbox.py）：
作业号 jN ↔ 进程组号、日志 /tmp/.cmd/<id>.log、退出码 /tmp/.cmd/<id>.rc、硬超时标记 /tmp/.cmd/<id>.timedout。
查状态用 `Sandbox.run_internal` 跑一段短脚本，不进日志目录、不占模型的命令。

不做的：CPU 时间的卡死诊断（日志有没有增长已经能看出进展，v2 里模型 24 次看了进度后主动停掉命令）。
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from ..sandbox import Sandbox
from ..types import AgentTool, TextContent, ToolResult
from .bash import BashDetails, OutputAccumulator, _format_seconds

if TYPE_CHECKING:
    from ..loop import AfterToolCall

WAIT_DEFAULT_S = 30.0
WAIT_MAX_S = 300.0
WAIT_POLL_S = 0.2
OUTPUT_DEFAULT_LINES = 50
# wait 和页脚里每个作业最多显示的新输出行数
WAIT_LINES = 20
FOOTER_LINES = 15
# 从日志末尾最多取这么多字节再折叠 \r、取末尾几行（进度条一行可能几十 KB）
TAIL_BYTES = 64 * 1024
SHOW_MAX_BYTES = 8 * 1024
KILL_GRACE_S = 2.0
PREVIEW_CHARS = 80

# $1 = 模式（status / wait / kill），$2 = wait 的轮询次数（每次 0.2 秒），$3 = 每个作业最多取的字节数，
# 之后每个作业 5 个参数：pid、日志、退出码文件、超时标记文件、已看过的字节数。
# 每个作业输出一行：状态 退出码 日志字节数 超时标记 新输出的 base64（状态：running / exited / gone）。
# 进程组首进程的存活看 /proc/<pid>/stat 而不是 kill -0：包装脚本被杀后它的子进程会成为僵尸
# （容器的 1 号进程是 sleep，不回收僵尸），kill -0 对僵尸仍然成功。
_STATUS = r"""
mode=$1; polls=$2; maxb=$3; shift 3
alive() { local s; read -r s < "/proc/$1/stat" 2>/dev/null || return 1; s=${s##*) }; [ "${s%% *}" != Z ]; }
finished() { [ -f "$2" ] || ! alive "$1"; }
if [ "$mode" = kill ]; then
  args=("$@")
  for ((k = 0; k < ${#args[@]}; k += 5)); do kill -TERM -- "-${args[k]}" 2>/dev/null; done
  for ((i = 0; i < 10; i++)); do
    left=0
    for ((k = 0; k < ${#args[@]}; k += 5)); do finished "${args[k]}" "${args[k+2]}" || left=1; done
    [ "$left" = 0 ] && break
    sleep 0.2
  done
  for ((k = 0; k < ${#args[@]}; k += 5)); do kill -KILL -- "-${args[k]}" 2>/dev/null; done
  sleep 0.2
fi
if [ "$mode" = wait ]; then
  args=("$@")
  for ((i = 0; i < polls; i++)); do
    for ((k = 0; k < ${#args[@]}; k += 5)); do finished "${args[k]}" "${args[k+2]}" && break 2; done
    sleep 0.2
  done
fi
while [ $# -gt 0 ]; do
  pid=$1 log=$2 rc=$3 to=$4 off=$5; shift 5
  if [ -f "$rc" ]; then state=exited; code=$(cat "$rc")
  elif alive "$pid"; then state=running; code=-
  else
    # 首进程刚结束、包装脚本还没写退出码：稍等再看一次
    sleep 0.1
    if [ -f "$rc" ]; then state=exited; code=$(cat "$rc"); else state=gone; code=-; fi
  fi
  size=$(stat -c %s "$log" 2>/dev/null || echo 0)
  new=$((size - off)); [ "$new" -lt 0 ] && new=0
  take=$new; [ "$take" -gt "$maxb" ] && take=$maxb
  if [ "$take" -gt 0 ]; then
    b64=$(tail -c +$((size - take + 1)) "$log" | head -c "$take" | base64 -w0)
  else
    b64=
  fi
  [ -f "$to" ] && t=1 || t=0
  echo "$state $code $size $t ${b64:--}"
done
"""


@dataclass(kw_only=True)
class Job:
    id: str
    pid: int
    log_path: str
    rc_path: str
    timedout_path: str
    command: str
    started: float  # time.monotonic()，命令开始执行的时刻
    hard_timeout: float | None
    seen_bytes: int = 0  # 日志里模型已经看过的原始字节数
    state: str = "running"  # running / exited / gone（进程没了但没写退出码，例如包装脚本被杀）
    exit_code: int | None = None
    timed_out: bool = False
    notified: bool = False  # 结束状态是否已经交给模型

    @property
    def preview(self) -> str:
        line = " ".join(self.command.split())
        return line if len(line) <= PREVIEW_CHARS else line[: PREVIEW_CHARS - 3] + "..."


@dataclass(kw_only=True)
class JobStatus:
    job: Job
    new_bytes: int  # 这次查看前，没看过的新输出字节数
    new_text: str  # 新输出的末尾几行（\r 已折叠）


@dataclass(kw_only=True)
class JobDetails:
    """job 工具结果的 details，以及 bash 工具开出作业时的 details 字段。轨迹和归因指标用。"""

    action: str
    job_ids: list[str] = field(default_factory=list)
    waited_s: float | None = None


Emit = Callable[[dict[str, Any]], None]


class JobManager:
    def __init__(self, sandbox: Sandbox, emit: Emit | None = None):
        self.sandbox = sandbox
        self.jobs: dict[str, Job] = {}
        self._emit = emit or (lambda _event: None)

    def register(
        self, *, pid: int, exec_id: str, command: str, seconds: float, seen_bytes: int, hard_timeout: float | None
    ) -> Job:
        job_id = f"j{len(self.jobs) + 1}"
        base = f"/tmp/.cmd/{exec_id}"
        job = Job(
            id=job_id,
            pid=pid,
            log_path=f"{base}.log",
            rc_path=f"{base}.rc",
            timedout_path=f"{base}.timedout",
            command=command,
            started=time.monotonic() - seconds,
            hard_timeout=hard_timeout,
            seen_bytes=seen_bytes,
        )
        self.jobs[job_id] = job
        self._emit({"type": "job_start", "job_id": job_id, "pid": pid, "log_path": job.log_path, "after_s": round(seconds, 3)})
        return job

    def resolve(self, ids: list[str]) -> list[Job]:
        unknown = [i for i in ids if i not in self.jobs]
        if unknown:
            known = ", ".join(self.jobs) or "none"
            raise ValueError(f"Unknown job id: {', '.join(unknown)}. Known jobs: {known}")
        return [self.jobs[i] for i in dict.fromkeys(ids)]

    def pending(self) -> list[Job]:
        """还没交代完的作业：在跑的，以及结束了但模型还没看到结果的。"""
        return [j for j in self.jobs.values() if not j.notified]

    async def check(
        self, jobs: list[Job], *, mode: str = "status", wait_s: float = 0.0, lines: int = WAIT_LINES, mark_seen: bool = True
    ) -> list[JobStatus]:
        """在容器里查一次这些作业（wait：先等到任一结束或超时；kill：先停掉），更新作业表。

        mark_seen：把新输出算作模型已经看过（显示了末尾几行就算，和 bash 截断输出一样，完整的在日志里）。
        """
        if not jobs:
            return []
        polls = int(wait_s / WAIT_POLL_S + 0.999) if mode == "wait" else 0
        args = [mode, str(polls), str(TAIL_BYTES)]
        for job in jobs:
            args += [str(job.pid), job.log_path, job.rc_path, job.timedout_path, str(job.seen_bytes)]
        rc, stdout = await self.sandbox.run_internal(_STATUS, args)
        rows = stdout.decode(errors="replace").splitlines()
        if rc != 0 or len(rows) != len(jobs):
            raise RuntimeError(f"job status check failed (exit {rc}): {stdout.decode(errors='replace')[-500:]}")
        statuses = []
        for job, row in zip(jobs, rows):
            state, code, size, timed_out, b64 = row.split(" ")
            was_running = job.state == "running"
            job.state = state
            job.exit_code = None if code == "-" else int(code)
            job.timed_out = timed_out == "1"
            new_bytes = max(int(size) - job.seen_bytes, 0)
            raw = b"" if b64 == "-" else base64.b64decode(b64)
            statuses.append(JobStatus(job=job, new_bytes=new_bytes, new_text=_last_lines(raw, lines)))
            if mark_seen:
                job.seen_bytes = max(int(size), job.seen_bytes)
            if was_running and state != "running":
                self._emit(
                    {
                        "type": "job_end",
                        "job_id": job.id,
                        "state": state,
                        "exit_code": job.exit_code,
                        "timed_out": job.timed_out,
                        "seen_after_s": round(time.monotonic() - job.started, 3),
                    }
                )
        return statuses

    def mark_notified(self, statuses: list[JobStatus]) -> None:
        for status in statuses:
            if status.job.state != "running":
                status.job.notified = True

    async def footer(self, *, tool_call_id: str, exclude: set[str]) -> str | None:
        """工具结果末尾的作业页脚。没有要交代的作业时返回 None（不去查容器）。"""
        jobs = [j for j in self.pending() if j.id not in exclude]
        if not jobs:
            return None
        statuses = await self.check(jobs, lines=FOOTER_LINES, mark_seen=False)
        blocks = []
        for status in statuses:
            job = status.job
            if job.state == "running":
                blocks.append(_running_line(status))
            else:
                job.seen_bytes += status.new_bytes
                blocks.append(_finished_block(status))
        self.mark_notified(statuses)
        delivered = [s.job.id for s in statuses if s.job.state != "running"]
        running = [s.job.id for s in statuses if s.job.state == "running"]
        self._emit({"type": "job_notice", "tool_call_id": tool_call_id, "delivered": delivered, "running": running})
        return "[background jobs]\n" + "\n".join(blocks)


def _last_lines(raw: bytes, lines: int) -> str:
    acc = OutputAccumulator(max_lines=lines, max_bytes=SHOW_MAX_BYTES)
    acc.append(raw)
    acc.finish()
    return acc.snapshot().content


def _age(job: Job) -> str:
    return f"{round(time.monotonic() - job.started)}s"


def _size(nbytes: int) -> str:
    if nbytes < 1024:
        return f"{nbytes}B"
    if nbytes < 1024 * 1024:
        return f"{nbytes / 1024:.1f}KB"
    return f"{nbytes / 1024 / 1024:.1f}MB"


def _state_text(job: Job) -> str:
    if job.state == "running":
        return f"still running ({_age(job)} so far)"
    if job.timed_out:
        return f"was killed at its {_format_seconds(job.hard_timeout or 0)}-second timeout (started {_age(job)} ago)"
    if job.state == "gone":
        return f"is no longer running, exit code unknown (started {_age(job)} ago)"
    return f"exited with code {job.exit_code} (started {_age(job)} ago)"


def _running_line(status: JobStatus) -> str:
    job = status.job
    return f"{job.id} running {_age(job)} | +{_size(status.new_bytes)} unread output | {job.preview}"


def _finished_block(status: JobStatus) -> str:
    job = status.job
    head = f"{job.id} {_state_text(job)}: {job.preview}"
    if not status.new_text:
        return head + "\n(no new output)"
    return f"{head}\nLast lines of its output (full log: {job.log_path}):\n{status.new_text.rstrip()}"


def _report(status: JobStatus, *, new_only: bool) -> str:
    job = status.job
    head = f"{job.id} {_state_text(job)}: {job.preview}"
    if status.new_bytes == 0 and new_only:
        return head + "\n(no new output since last check)"
    label = f"New output since last check ({_size(status.new_bytes)}), last lines" if new_only else "Last lines of its output"
    return f"{head}\n{label} (full log: {job.log_path}):\n{(status.new_text or '(empty)').rstrip()}"


JOB_DESCRIPTION = (
    "Manage commands running in the background: those started with bash `background: true`, and those moved to the "
    "background after running for 60 seconds. Actions: `wait` blocks until any of the given jobs (default: all running "
    f"jobs) exits or `timeout` seconds pass (default {_format_seconds(WAIT_DEFAULT_S)}, max {_format_seconds(WAIT_MAX_S)}), "
    "then reports each job's status and its new output; `output` shows the last `lines` lines of a job's output "
    f"(default {OUTPUT_DEFAULT_LINES}); `kill` stops jobs (SIGTERM, then SIGKILL). Finished jobs are also reported "
    "automatically at the end of later tool results."
)

JOB_PROMPT_SNIPPET = "Wait for, inspect, or stop background jobs started by bash"

JOB_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "description": "One of: wait, output, kill"},
        "ids": {"type": "array", "items": {"type": "string"}, "description": "Job ids such as j1 (optional for wait)"},
        "timeout": {"type": "number", "description": "wait only: seconds to wait at most (optional)"},
        "lines": {"type": "integer", "description": "output only: number of lines to show (optional)"},
    },
    "required": ["action"],
}


def create_job_tool(manager: JobManager) -> AgentTool:
    async def execute(_tool_call_id: str, args: dict[str, Any]) -> ToolResult:
        action = args["action"]
        ids: list[str] = args.get("ids") or []
        if action == "wait":
            timeout = args.get("timeout", WAIT_DEFAULT_S)
            if not 0 <= timeout <= WAIT_MAX_S:
                raise ValueError(f"Invalid timeout: must be between 0 and {_format_seconds(WAIT_MAX_S)} seconds")
            jobs = manager.resolve(ids) if ids else manager.pending()
            if not jobs:
                return ToolResult(content=[TextContent(text="No background jobs to wait for.")], details=JobDetails(action=action))
            started = time.monotonic()
            statuses = await manager.check(jobs, mode="wait", wait_s=timeout)
            waited = time.monotonic() - started
            manager.mark_notified(statuses)
            text = "\n\n".join(_report(s, new_only=True) for s in statuses)
            details = JobDetails(action=action, job_ids=[j.id for j in jobs], waited_s=round(waited, 3))
            return ToolResult(content=[TextContent(text=text)], details=details)
        if action == "output":
            if not ids:
                raise ValueError("output needs ids")
            lines = args.get("lines", OUTPUT_DEFAULT_LINES)
            if lines < 1:
                raise ValueError("Invalid lines: must be at least 1")
            jobs = manager.resolve(ids)
            # 从头看末尾 lines 行，不只是新输出：先把已看位置清零，查完再记到末尾。
            for job in jobs:
                job.seen_bytes = 0
            statuses = await manager.check(jobs, lines=lines)
            manager.mark_notified(statuses)
            text = "\n\n".join(_report(s, new_only=False) for s in statuses)
            return ToolResult(content=[TextContent(text=text)], details=JobDetails(action=action, job_ids=[j.id for j in jobs]))
        if action == "kill":
            if not ids:
                raise ValueError("kill needs ids")
            jobs = manager.resolve(ids)
            statuses = await manager.check(jobs, mode="kill")
            manager.mark_notified(statuses)
            text = "\n\n".join(_report(s, new_only=True) for s in statuses)
            return ToolResult(content=[TextContent(text=text)], details=JobDetails(action=action, job_ids=[j.id for j in jobs]))
        raise ValueError(f"Invalid action: {action}. Use wait, output, or kill")

    return AgentTool(name="job", description=JOB_DESCRIPTION, parameters=JOB_PARAMETERS, execute=execute)


def create_footer_hook(manager: JobManager) -> Callable[["AfterToolCall"], Any]:
    """loop 的 after_tool_call：有没交代完的作业时，在工具结果末尾追加作业页脚。

    这条结果自己已经报过的作业（bash 刚开出的、job 工具查过的）不再重复。页脚只追加在工具结果里，
    不改系统提示，不破坏前缀缓存。
    """

    async def hook(call: "AfterToolCall") -> list[TextContent] | None:
        details = call.result.details
        exclude: set[str] = set()
        if isinstance(details, BashDetails) and details.job_id:
            exclude.add(details.job_id)
        elif isinstance(details, JobDetails):
            exclude.update(details.job_ids)
        footer = await manager.footer(tool_call_id=call.tool_call.id, exclude=exclude)
        if footer is None:
            return None
        content = list(call.result.content)
        if content:
            last = content[-1]
            content[-1] = TextContent(text=f"{last.text}\n\n{footer}" if last.text else footer)
        else:
            content.append(TextContent(text=footer))
        return content

    return hook
