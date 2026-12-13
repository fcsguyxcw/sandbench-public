"""沙箱执行接口，以及它的 Docker 实现。

工具只通过 `Sandbox` 运行命令、读写文件，不知道背后是 docker exec 还是别的东西。
接口形状对应 pi bash 工具的 `BashOperations.exec`（coding-agent/src/core/tools/bash.ts:79-98）：
输出以字节块流式回调，返回退出码；超时抛异常。在 pi 之外加了一样东西：软超时（见下）。

## docker exec 的坑：杀掉宿主机上的客户端，容器里的进程不会死

`docker exec` 在宿主机上只是一个客户端，命令真正跑在容器里、由 dockerd 管理。
杀掉客户端进程只是断开了连接，容器里的进程照常运行（tests/test_docker_sandbox.py 里有测试证明）。
所以“杀命令”必须在容器里做；反过来，软超时正是利用这一点：断开客户端，命令留在容器里接着跑。

## 一条命令怎么跑（包装脚本 _WRAPPER）

1. 命令原文从 stdin 写进容器里的脚本文件 /tmp/.cmd/<id>.sh，不放在 argv 里。v1 里模型扫 /proc/*/cmdline 找进程时，
   因为命令原文出现在包装进程的 cmdline 里，把包装进程一起杀了（内部实验记录 第 2 步 12-04 的轨迹审核，4 条轨迹）。
2. `set -m` 让后台启动的命令自成一个进程组，组号 = 它的 pid；输出从一开始就写进日志 /tmp/.cmd/<id>.log。
   包装脚本用 `tail -f --pid` 跟着日志把输出流回客户端，命令结束后 tail 读完剩下的内容再退出。
   命令的 stdout 是文件而不是管道，所以命令自己 `&` 起的后台进程不会占住管道，客户端断开也不会让命令收到 SIGPIPE。
3. 退出码写进 /tmp/.cmd/<id>.rc。日志和退出码文件留在容器里：截断时日志就是“完整输出”文件，转入后台后模型靠它们看进展。
4. 硬超时（调用方的 timeout）由容器里的看门狗执行：到点 `kill -KILL -- -<pgid>` 杀整个进程组（对应 pi 的 killProcessTree），
   并在包装脚本的 stderr 上留下超时标记。命令已转入后台、宿主机不再跟着时，硬超时照样有效。
5. 包装脚本的 stderr 是协议通道：第一行报 pid，超时时报标记；其余内容都是包装脚本或 docker 本身的报错。

软超时（调用方的 soft_timeout）：命令跑过这个秒数还没结束，宿主机断开客户端、命令留在容器里接着跑，抛 CommandBackgrounded。
它不是 pi 的行为：pi 的命令一直阻塞到结束或超时。v1 里 18 条命令阻塞到超时共 3,381 秒，12 条除了超时提示什么都没返回；
限制单次阻塞、把长命令转入后台，模型每隔一段时间就能看到进展、自己决定等、换路还是停（内部实验记录 第 2 步 12-04）。

调用方也可以一开始就要后台执行（soft_timeout=0，bash 工具的 background 参数）：拿到 pid 就断开客户端。
命令在拿到 pid 之前就跑完的，照常返回结果。

整题被取消时，正在跟着的命令在容器里被杀掉（和超时一样杀进程组）；已经转入后台的命令不管，它们和模型自己 nohup 起的进程一样留着。

已知没覆盖到的情况：命令里自己 setsid / 双 fork 脱离进程组的后台进程，杀进程组杀不到它。
pi 在宿主机上也有同样的限制（bash.ts:100-112 的 ShellTimeoutError 说明）。靠销毁整个容器兜底（lifecycle.py）。

## 资源限制（内部实验记录 第 4 步）

- CPU：`--cpuset-cpus` 绑定专属的核。死循环只能占满分到的核，同时跑的题和宿主机自己用别的核。
- 内存：`--memory` 加上等量的 `--memory-swap`，即不许用 swap。只给 `--memory` 时 docker 允许再用同样大小的 swap，
  内存炸弹会把宿主机拖进换页，而不是在容器里被 OOM 杀掉。
- 进程数：`--pids-limit`（线程也算）。没有它，一个 fork 炸弹能耗尽宿主机的 pid，同时跑的题和 docker 自己都起不了新进程。
- 网络：容器保留外网，连不到宿主机、云元数据服务和别的容器；靠宿主机上的 iptables（docs/CLOUD.md），每批开跑前预检。
- 没隔离的：磁盘。overlay2 建在 ext4 上时 `--storage-opt size` 不可用，一道题能写满宿主机的磁盘；内核是共享的（第 7 步比 gVisor）。

## 容器里不留 harness 的名字

pid 文件目录和 `bash -c` 的 $0 在容器里 ps / ls 可见。v1 的 agent 靠旧名字 `/tmp/.projectb`、`projectb-exec`
认出了 harness，还去 GitHub 搜它（docs/RESULTS.md 的 db-wal-recovery）。所以都用中性的名字。
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import io
import secrets
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Protocol, TypeVar

OnData = Callable[[bytes], None]

CMD_DIR = "/tmp/.cmd"

# 硬超时由容器里的看门狗执行；宿主机多等这么久还没收到结果，就自己去容器里杀（例如看门狗本身没起来）。
HARD_TIMEOUT_GRACE_S = 10.0

# 和 stress 单次操作的预算一致。内部 job wait 可以等待 300 秒，另留通信余量。
DOCKER_TIMEOUT_S = 120.0
INTERNAL_TIMEOUT_S = 330.0
CLIENT_EXIT_S = 5.0

_TIMEOUT_MARK = "__timed_out__"

# 每个容器最多这么多个进程和线程。子集里并行度最高的是 `make -j4` 一类的编译和带线程池的 Python，
# 远用不到这个数；宿主机的 pid 上限按 Ubuntu 默认的 4194304 算，4 道题同时跑也碰不到。
PIDS_LIMIT = 4096


@dataclass(frozen=True)
class ExecResult:
    exit_code: int  # 被信号杀死时为 128 + 信号编号
    output_path: str  # 容器里的完整原始输出


class CommandTimeout(Exception):
    """命令到了硬超时，已在沙箱内终止。"""

    def __init__(self, output_path: str):
        super().__init__(f"command timed out; output in {output_path}")
        self.output_path = output_path


class CommandBackgrounded(Exception):
    """命令到了软超时，仍在沙箱里运行。"""

    def __init__(self, *, pid: int, exec_id: str, output_path: str, exit_code_path: str, seconds: float):
        super().__init__(f"command still running as pid {pid}")
        self.pid = pid
        self.exec_id = exec_id
        self.output_path = output_path
        self.exit_code_path = exit_code_path
        self.seconds = seconds


class SandboxError(Exception):
    """沙箱本身出错（容器不在、docker 报错），不是被执行命令的失败。"""


class Sandbox(Protocol):
    async def exec(
        self, command: str, *, on_data: OnData, timeout: float | None = None, soft_timeout: float | None = None
    ) -> ExecResult:
        """在沙箱的工作目录里用 bash 执行命令，stdout 和 stderr 合并后流式回调。

        timeout：到点终止命令，抛 CommandTimeout。soft_timeout：到点还没结束、且 timeout 更长或没给，
        命令留在沙箱里接着跑，抛 CommandBackgrounded。
        """
        ...

    async def read_file(self, path: str) -> bytes: ...

    async def write_file(self, path: str, data: bytes) -> None: ...

    async def run_internal(self, script: str, args: list[str]) -> tuple[int, bytes]:
        """harness 自己的短脚本（查后台作业的状态等）：不走包装脚本、不留日志，返回 (退出码, stdout)。
        stderr 非空视为沙箱出错，抛 SandboxError。脚本必须自己会结束：取消时只断开客户端，容器里的脚本照常跑完。"""
        ...


# $1 = 本次执行的 id，$2 = 硬超时秒数（空 = 不限），命令原文从 stdin 读。stdin 关闭、stderr 并入 stdout，与 pi 一致（bash.ts:130-136）。
# 看门狗和命令一样在 set -m 下启动，自成进程组，命令结束后连同它的 sleep 一起杀掉。
_WRAPPER = r"""
d=/tmp/.cmd; id=$1; hard=$2
mkdir -p "$d"
cat > "$d/$id.sh"
: > "$d/$id.log"
# set -m 期间命令若已结束，bash 会往自己的 stderr 写作业通知（"[1]+ Done ..."），混进下面的协议行。
# 这段窗口里把包装脚本的 stderr 指到 /dev/null，set +m 之后恢复；子进程各自重定向了输出，并关掉备份的 fd 9。
exec 9>&2 2>/dev/null
set -m
bash "$d/$id.sh" </dev/null >"$d/$id.log" 2>&1 9>&- &
pid=$!
wpid=
if [ -n "$hard" ]; then
  { sleep "$hard"; kill -0 "$pid" 2>/dev/null && : > "$d/$id.timedout" && kill -KILL -- "-$pid"; } </dev/null >/dev/null 2>&1 9>&- &
  wpid=$!
fi
set +m
exec 2>&9 9>&-
echo "$pid" > "$d/$id.pid"
echo "pid $pid" >&2
# -s 0.01：tail 每 10ms 查一次命令是否结束。默认 1 秒会让每条命令多等最多 1 秒；本机实测 echo 一条命令
# 92ms（旧实现）→ 108ms（0.01）/ 158ms（0.05）。
tail -n +1 -s 0.01 -f --pid="$pid" "$d/$id.log" &
tpid=$!
# 命令被信号杀死时 bash 回收作业会往自己的 stderr 打 "Killed" 一类的通知，stderr 是协议通道，屏蔽掉。
{ wait "$pid"; } 2>/dev/null
rc=$?
echo "$rc" > "$d/$id.rc"
rm -f "$d/$id.pid"
[ -n "$wpid" ] && kill -- "-$wpid" 2>/dev/null
wait "$tpid"
# 超时标记文件留着：命令转入后台后，作业表靠它报告“到硬超时被杀”（tools/jobs.py）。
if [ -f "$d/$id.timedout" ]; then
  echo __timed_out__ >&2
fi
exit "$rc"
"""

# 退出码借用 errno：2 = ENOENT，21 = EISDIR，13 = EACCES。
_READ = r"""
[ -e "$1" ] || exit 2
[ -d "$1" ] && exit 21
[ -r "$1" ] || exit 13
exec cat -- "$1"
"""

_KILL = r"""
f="/tmp/.cmd/$1.pid"
[ -f "$f" ] || exit 0
kill -KILL -- "-$(cat "$f")" 2>/dev/null
rm -f "$f"
exit 0
"""


async def _docker(
    *args: str, input_data: bytes | None = None, check: bool = True, limit: float | None = None
) -> tuple[int, bytes, bytes]:
    return await _client("docker", *args, input_data=input_data, check=check, limit=limit)


async def _client(
    binary: str, *args: str, input_data: bytes | None = None, check: bool = True, limit: float | None = None
) -> tuple[int, bytes, bytes]:
    budget = DOCKER_TIMEOUT_S if limit is None else limit
    try:
        async with asyncio.timeout(budget):
            proc = await asyncio.create_subprocess_exec(
                binary, *args,
                stdin=asyncio.subprocess.PIPE if input_data is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await proc.communicate(input_data)
            except asyncio.CancelledError:
                # 杀客户端拦不住已受理的 docker run，迟到容器由 manager 按 owner 清点。
                await asyncio.shield(_kill_client(proc))
                raise
    except TimeoutError as e:
        raise SandboxError(f"{binary} {args[0]} timed out after {budget:g}s") from e
    rc = proc.returncode if proc.returncode is not None else -1
    if check and rc != 0:
        raise SandboxError(f"{binary} {' '.join(args[:2])} failed ({rc}): {stderr.decode(errors='replace').strip()}")
    return rc, stdout, stderr


_R = TypeVar("_R")


def _tracked(method: Callable[..., Awaitable[_R]]) -> Callable[..., Awaitable[_R]]:
    """记下沙箱的活动，供空闲回收判断（lifecycle.py）；已被回收的沙箱再被调用时直接报错。"""

    @functools.wraps(method)
    async def wrapper(self: ProcessSandbox, *args, **kwargs) -> _R:
        if self.reclaimed:
            raise SandboxError(f"sandbox {self.container_id[:12]} is gone: {self.reclaimed}")
        self.busy += 1
        try:
            return await method(self, *args, **kwargs)
        finally:
            self.busy -= 1
            self.last_active = time.monotonic()

    return wrapper


class ProcessSandbox:
    """一个长期运行的容器，命令通过 运行时的 exec 执行。"""

    def __init__(self, container_id: str):
        self.container_id = container_id
        # 空闲回收用：正在进行的调用数和最后一次调用结束的时间。长命令跑着的时候 busy > 0，不算空闲。
        self.busy = 0
        self.last_active = time.monotonic()
        # 被回收时写明原因；之后的调用都报这个错，不让 docker 报一句看不懂的 "No such container"。
        self.reclaimed: str | None = None


    def _exec_args(self, interactive: bool) -> list[str]:
        raise NotImplementedError

    async def _command(self, *args: str, input_data: bytes | None = None, check: bool = True,
                       limit: float | None = None) -> tuple[int, bytes, bytes]:
        return await _client(*self._exec_args(input_data is not None), *args,
                             input_data=input_data, check=check, limit=limit)

    async def remove(self) -> None:
        raise NotImplementedError

    @_tracked
    async def exec(
        self, command: str, *, on_data: OnData, timeout: float | None = None, soft_timeout: float | None = None
    ) -> ExecResult:
        exec_id = secrets.token_hex(8)
        output_path = f"{CMD_DIR}/{exec_id}.log"
        hard = "" if timeout is None else _format_seconds(timeout)
        try:
            async with asyncio.timeout(DOCKER_TIMEOUT_S):
                proc = await asyncio.create_subprocess_exec(
                    *self._exec_args(True), "bash", "-c", _WRAPPER, "bash", exec_id, hard,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
        except TimeoutError as e:
            raise SandboxError(f"{self._exec_args(True)[0]} exec spawn timed out after {DOCKER_TIMEOUT_S:g}s") from e
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        stderr_chunks: list[bytes] = []
        pid_known = asyncio.Event()

        async def feed_stdin() -> None:
            # 在 run() 里写，受超时控制。docker exec 一启动就失败（容器不在）时管道会断开：
            # 忽略它，让 docker 自己的报错从 stderr 出来，变成下面的 SandboxError。
            assert proc.stdin is not None
            try:
                proc.stdin.write(command.encode())
                await proc.stdin.drain()
                proc.stdin.close()
            except (BrokenPipeError, ConnectionResetError):
                pass

        async def pump_stdout() -> None:
            assert proc.stdout is not None
            while chunk := await proc.stdout.read(65536):
                on_data(chunk)

        async def pump_stderr() -> None:
            assert proc.stderr is not None
            while chunk := await proc.stderr.read(65536):
                stderr_chunks.append(chunk)
                if not pid_known.is_set() and _parse_stderr(stderr_chunks)[0] is not None:
                    pid_known.set()

        async def run() -> int:
            await asyncio.gather(feed_stdin(), pump_stdout(), pump_stderr())
            return await proc.wait()

        detachable = soft_timeout is not None and (timeout is None or timeout > soft_timeout)
        started = time.monotonic()
        run_task = asyncio.ensure_future(run())
        try:
            if detachable:
                assert soft_timeout is not None
                done, _ = await asyncio.wait({run_task}, timeout=soft_timeout)
                if not done:
                    # 软超时到了。断开前要知道命令的 pid：包装脚本启动慢（或 soft_timeout=0）时等它报上来，
                    # 最多等 HARD_TIMEOUT_GRACE_S；这期间命令跑完了就照常返回。
                    pid_wait = asyncio.ensure_future(pid_known.wait())
                    try:
                        await asyncio.wait({run_task, pid_wait}, timeout=HARD_TIMEOUT_GRACE_S, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        pid_wait.cancel()
                    if not run_task.done():
                        run_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await run_task
                        # 只断开客户端，命令留在容器里（见文件头）。
                        await _kill_client(proc)
                        pid, _, _ = _parse_stderr(stderr_chunks)
                        if pid is None:
                            raise SandboxError(
                                f"command was moved to the background but its pid is unknown: {_stderr_text(stderr_chunks)}"
                            )
                        raise CommandBackgrounded(
                            pid=pid,
                            exec_id=exec_id,
                            output_path=output_path,
                            exit_code_path=f"{CMD_DIR}/{exec_id}.rc",
                            seconds=time.monotonic() - started,
                        )
                rc = run_task.result()
            else:
                # pi bash.ts:150–165 未给 timeout 时不设命令时限。模型命令仍可转后台；
                # 这里限制没有软、硬时限的前台基础设施命令（环境探测、读判分等）。
                wait_limit = DOCKER_TIMEOUT_S if timeout is None else timeout + HARD_TIMEOUT_GRACE_S
                try:
                    rc = await asyncio.wait_for(run_task, wait_limit)
                except TimeoutError:
                    # 看门狗没在 timeout 之后 HARD_TIMEOUT_GRACE_S 秒内结束命令：宿主机自己去杀。
                    await self._terminate(proc, exec_id)
                    if timeout is None:
                        raise SandboxError(f"{self._exec_args(True)[0]} exec timed out after {wait_limit:g}s") from None
                    raise CommandTimeout(output_path) from None
        except asyncio.CancelledError:
            # 整题超时时调用方会取消我们：同样要在容器里杀掉命令，然后把取消继续往上传。
            run_task.cancel()
            await asyncio.shield(self._terminate(proc, exec_id))
            raise

        _, timed_out, other = _parse_stderr(stderr_chunks)
        if other:
            raise SandboxError(f"{self._exec_args(True)[0]} exec failed (exit {rc}): {other}")
        if timed_out:
            raise CommandTimeout(output_path)
        return ExecResult(exit_code=rc, output_path=output_path)

    async def _terminate(self, proc: asyncio.subprocess.Process, exec_id: str) -> None:
        try:
            await self._command("bash", "-c", _KILL, "bash", exec_id, limit=HARD_TIMEOUT_GRACE_S)
        except BaseException:
            # daemon 不可用时容器内进程可能还在，仍要收掉本机客户端并报告失败。
            await asyncio.shield(_kill_client(proc))
            raise
        try:
            await asyncio.wait_for(proc.wait(), HARD_TIMEOUT_GRACE_S)
        except TimeoutError:
            # 进程组已杀，客户端仍未退出：只能断开客户端。
            await _kill_client(proc)

    @_tracked
    async def write_file(self, path: str, data: bytes) -> None:
        await self._command(
            "bash", "-c", 'mkdir -p "$(dirname "$1")" && cat > "$1"', "bash", path,
            input_data=data,
        )

    @_tracked
    async def copy_in(self, host_path: str, container_path: str) -> None:
        """把宿主机目录（或文件）拷进容器。

        不用 `docker cp`：gVisor（runsc）默认用 `overlay2=root:self` 在 Sentry 内维护可写上层，
        `docker cp` 直接改宿主机底层目录，会被容器里已建好的目录（如 `mkdir -p /tests`）遮住导致看不到文件。
        改为经 `docker exec -i` 传 tar 流，写入走容器自己的 VFS/Sentry，runc 和 runsc 行为完全一致。
        """
        src = Path(host_path)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            if src.is_dir():
                for child in sorted(src.iterdir()):
                    tar.add(child, arcname=child.name)
            else:
                tar.add(src, arcname=src.name)
        await self._command(
            "bash", "-c", 'mkdir -p "$1" && tar -xf - -C "$1"', "bash", container_path,
            input_data=buf.getvalue(),
        )

    @_tracked
    async def run_internal(self, script: str, args: list[str]) -> tuple[int, bytes]:
        rc, stdout, stderr = await self._command(
            "bash", "-c", script, "bash", *args,
            check=False, limit=INTERNAL_TIMEOUT_S,
        )
        if stderr.strip():
            raise SandboxError(f"internal script failed ({rc}): {stderr.decode(errors='replace').strip()}")
        return rc, stdout

    @_tracked
    async def read_file(self, path: str) -> bytes:
        """读不到时抛 FileNotFoundError / IsADirectoryError / PermissionError，工具据此给出 pi 那样的错误码。

        相对路径基于容器的工作目录（docker exec 的默认目录，和 bash 命令一致）。
        """
        rc, stdout, stderr = await self._command("bash", "-c", _READ, "bash", path, check=False)
        if rc == 0:
            return stdout
        error = {2: FileNotFoundError, 21: IsADirectoryError, 13: PermissionError}.get(rc)
        if error is None:
            raise SandboxError(f"cannot read {path} ({rc}): {stderr.decode(errors='replace').strip()}")
        raise error(path)


class DockerSandbox(ProcessSandbox):
    async def _command(self, *args: str, input_data: bytes | None = None, check: bool = True,
                       limit: float | None = None) -> tuple[int, bytes, bytes]:
        return await _docker(*self._exec_args(input_data is not None)[1:], *args,
                             input_data=input_data, check=check, limit=limit)

    def _exec_args(self, interactive: bool) -> list[str]:
        return ["docker", "exec", *(["-i"] if interactive else []), self.container_id]

    @classmethod
    async def start(
        cls,
        image: str,
        *,
        cpuset: list[int] | None = None,
        memory_mb: int | None = None,
        platform: str | None = None,
        name: str | None = None,
        labels: dict[str, str] | None = None,
        runtime: str | None = None,
        network: str | None = None,
    ) -> DockerSandbox:
        args = ["run", "-d", "--pids-limit", str(PIDS_LIMIT)]
        if runtime:
            # 压测和第 7 步比 runc / gVisor（runsc）用；不给时用 docker 的默认运行时，和之前完全一样。
            args += ["--runtime", runtime]
        if network:
            # 第 7 步 Docker vs Direct OCI 正交对比时两侧都用 --network none，保持只有一个变量。
            args += ["--network", network]
        if name:
            args += ["--name", name]
        for key, value in (labels or {}).items():
            # label 只在宿主机的 docker 里可见，容器里看不到（没有挂 docker socket），不会暴露 harness 的名字。
            args += ["--label", f"{key}={value}"]
        if platform:
            args += ["--platform", platform]
        if cpuset is not None:
            # 绑定具体的核，不用 --cpus：--cpus 只限 CPU 配额，容器里 nproc 仍报宿主机的全部核，
            # v1 里 `make -j$(nproc)`、`xargs -P8` 在 1 核容器里按 8 核并行（内部实验记录 第 2 步 12-04）。
            # 绑核后 nproc（sched_getaffinity）只报分到的核数，配额也自然是这几个核。
            args += ["--cpuset-cpus", ",".join(str(c) for c in cpuset)]
        if memory_mb is not None:
            args += ["--memory", f"{memory_mb}m", "--memory-swap", f"{memory_mb}m"]  # 等量即不许用 swap
        # 覆盖镜像自己的 entrypoint，让容器只是待命；工作目录沿用镜像的 WORKDIR。
        args += ["--entrypoint", "sleep", image, "infinity"]
        _, stdout, _ = await _docker(*args)
        return cls(stdout.decode().strip())

    async def remove(self) -> None:
        rc, _, err = await _docker("rm", "-f", self.container_id, check=False)
        # 上次 rm 已生效但响应丢失，或另一个对账进程先删完。
        if rc and b"No such container:" not in err:
            raise SandboxError(f"docker rm {self.container_id} failed ({rc}): {err.decode(errors='replace').strip()}")

    async def ip_address(self) -> str:
        # 从默认网桥 bridge 的条目里取。顶层的 .NetworkSettings.IPAddress 在 Docker 29 里去掉了（之前已废弃）。
        _, stdout, _ = await _docker(
            "inspect", "--format", '{{with index .NetworkSettings.Networks "bridge"}}{{.IPAddress}}{{end}}', self.container_id
        )
        address = stdout.decode().strip()
        if not address:
            raise SandboxError(f"container {self.container_id[:12]} has no address on the default bridge")
        return address


def _format_seconds(value: float) -> str:
    """给容器里的 sleep 用：整数不带小数点。"""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


async def _kill_client(proc: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    try:
        await asyncio.wait_for(proc.wait(), CLIENT_EXIT_S)
    except TimeoutError as e:
        raise SandboxError(f"Sandbox client did not exit after kill within {CLIENT_EXIT_S:g}s") from e


def _stderr_text(chunks: list[bytes]) -> str:
    return b"".join(chunks).decode(errors="replace")


def _parse_stderr(chunks: list[bytes]) -> tuple[int | None, bool, str]:
    """包装脚本的 stderr：pid 行、超时标记，其余是报错。"""
    pid: int | None = None
    timed_out = False
    other: list[str] = []
    for line in _stderr_text(chunks).splitlines():
        if pid is None and line.startswith("pid ") and line[4:].isdigit():
            pid = int(line[4:])
        elif line == _TIMEOUT_MARK:
            timed_out = True
        elif line.strip():
            other.append(line)
    return pid, timed_out, "\n".join(other)


# ---- 宿主机隔离预检 ----
#
# 容器保留外网（和 Harbor 一致），但不能连到宿主机本身：v1 里 agent 扫过网桥地址 172.17.0.1 的端口（22 开着）。
# 封锁靠云主机上的 iptables（docs/CLOUD.md），harness 每批开跑前用这个预检确认规则真的生效。
#
# 判据：规则是 DROP，所以连接会一直等到超时。连上、或者被拒（RST），都说明包到了对方；
# “没有路由”之类的错误说明这台机器上本来就没有这个地址（例如不在云上时的元数据地址），不算到达。

PROBE_TIMEOUT_S = 3


async def docker_cpus() -> int:
    """docker 能用的核数（云主机上就是宿主机的核数；Mac 上是 Docker Desktop 虚拟机的核数）。"""
    _, stdout, _ = await _docker("info", "--format", "{{.NCPU}}")
    return int(stdout.decode().strip())


async def bridge_gateway() -> str:
    """默认网桥在宿主机这一侧的地址，容器访问宿主机走它。"""
    _, stdout, _ = await _docker("network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}")
    gateway = stdout.decode().strip()
    if not gateway:
        raise SandboxError("cannot find the gateway of docker network 'bridge'")
    return gateway


async def probe(box: Sandbox, targets: list[tuple[str, int]]) -> list[str]:
    reached = []
    for host, port in targets:
        chunks: list[bytes] = []
        # bash 的 /dev/tcp：连上返回 0；被拒立刻返回 1 并打印 Connection refused；被 DROP 就卡住，由 timeout 以 124 结束。
        result = await box.exec(f"timeout {PROBE_TIMEOUT_S} bash -c 'echo > /dev/tcp/{host}/{port}'", on_data=chunks.append)
        rc = result.exit_code
        out = b"".join(chunks).decode(errors="replace")
        if rc == 127:
            raise SandboxError(f"host probe needs `timeout` in the image: {out.strip()}")
        if rc == 0 or "Connection refused" in out:
            reached.append(f"{host}:{port}")
    return reached
