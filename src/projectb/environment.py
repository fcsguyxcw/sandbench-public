"""环境感知：session 开始时探测一次沙箱，写进系统提示的 <environment> 段。

pi 没有这一段（它跑在用户自己的机器上，用户知道环境）。我们的 agent 跑在没见过的镜像里，loop 替模型探测一次，
相当于给它带来新的信息。

写法分两类：
- 一个 session 内不会变的写成事实：操作系统、架构、核数、内存上限、磁盘剩余、用户，以及“无人值守”。
- 会被 agent 自己改变的写成开局快照：工作目录下有哪些文件（两层、最多 WORKSPACE_MAX_ENTRIES 条），明确标注
  “开局时、你的命令运行之前”。容器里只有 agent 会改东西，它改过什么上下文里都有记录，所以不会把快照当成现状。
  依据：v2 每批 63–71 道题在前 2 轮就跑了 ls / find（内部实验记录 第 2 步 12-07 的 v3 决定）。
过程中不重新探测：改系统提示会破坏前缀缓存，也还没有证据需要。

v2 还列过“开局时有哪些常用命令”（python3、curl、apt-get……），v3 删掉了：exit 127 从 97 次降到 10 次，但三批只省了约
75 秒；它同时告诉模型“没有 curl、但有 apt-get”，去掉了 v1 里偶然存在的门槛，上网搜题的轨迹从 11 条增加到 20 条，
作弊 3 → 7（docs/RESULTS.md 的“v2 改动归因”）。

只放在系统提示里、只探测一次，用 pi 的自定义段机制（system-prompt.ts 的 customSections，渲染在 <cwd> 之后）。
"""

from __future__ import annotations

from dataclasses import dataclass

WORKSPACE_MAX_ENTRIES = 40
WORKSPACE_DEPTH = 2

# 每行一个 key=value。内存上限读 cgroup：容器里的 /proc/meminfo 报的是宿主机的内存，会误导模型；
# 没有上限（"max" 或读不到）时才退回 MemTotal。
_PROBE = r"""
. /etc/os-release 2>/dev/null
echo "os=${PRETTY_NAME:-unknown}"
echo "arch=$(uname -m 2>/dev/null || echo unknown)"
echo "cpus=$(nproc 2>/dev/null || echo unknown)"
limit=
if [ -r /sys/fs/cgroup/memory.max ]; then limit=$(cat /sys/fs/cgroup/memory.max)
elif [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then limit=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
fi
echo "memory_limit=${limit:-unknown}"
echo "memory_total_kb=$(sed -n 's/^MemTotal: *\([0-9]*\) kB/\1/p' /proc/meminfo 2>/dev/null)"
echo "disk_free_kb=$(df -Pk . 2>/dev/null | sed -n '2p' | tr -s ' ' | cut -d' ' -f4)"
echo "user=$(id -un 2>/dev/null || echo unknown)"
# 工作目录快照：类型（d / f / l …）、字节数、相对路径。.git 里面的东西不列。路径里有换行的条目会被拆成两行，
# 解析时丢掉不合格式的行；数量另外报，渲染时写明还有多少条没列出。
find . -mindepth 1 -maxdepth DEPTH \( -path ./.git -prune -o -true \) -print 2>/dev/null | wc -l | sed 's/^ */ws_total=/'
find . -mindepth 1 -maxdepth DEPTH \( -path ./.git -prune -o -true \) -printf 'ws=%y %s %P\n' 2>/dev/null | LC_ALL=C sort -k3 | head -n MAX
echo "probe_done=1"
""".replace("DEPTH", str(WORKSPACE_DEPTH)).replace("MAX", str(WORKSPACE_MAX_ENTRIES))

# cgroup v1 没有上限时报一个接近 2^63 的数
_NO_LIMIT = 1 << 60

NON_INTERACTIVE = (
    "This session is non-interactive: nobody will answer questions or confirm choices. Make reasonable decisions "
    "yourself and carry the task through to the end. The session ends when you reply without calling a tool."
)


@dataclass(kw_only=True)
class Environment:
    os: str
    arch: str
    cpus: str
    memory: str  # 已格式化，如 "2.0 GiB (container limit)"
    disk_free: str
    user: str
    workspace: list[tuple[str, int, str]]  # (类型, 字节数, 相对路径)，按路径排序，最多 WORKSPACE_MAX_ENTRIES 条
    workspace_total: int


def probe_script() -> str:
    return _PROBE


def parse_probe(output: str) -> Environment:
    """解析探测脚本的输出。缺了必需的行（脚本没跑完）直接抛错，不拿默认值充数。"""
    values: dict[str, str] = {}
    workspace: list[tuple[str, int, str]] = []
    for line in output.splitlines():
        key, sep, value = line.partition("=")
        if not sep:
            continue
        if key == "ws":
            kind, _, rest = value.partition(" ")
            size, _, path = rest.partition(" ")
            if kind and size.isdigit() and path:
                workspace.append((kind, int(size), path))
        else:
            values[key] = value.strip()
    required = ("os", "arch", "cpus", "memory_limit", "disk_free_kb", "user", "ws_total", "probe_done")
    absent = [k for k in required if k not in values]
    if absent or not values["ws_total"].isdigit():
        raise ValueError(f"environment probe output is incomplete (missing {absent}): {output!r}")
    return Environment(
        os=values["os"],
        arch=values["arch"],
        cpus=values["cpus"],
        memory=_format_memory(values["memory_limit"], values.get("memory_total_kb", "")),
        disk_free=_format_kib(values["disk_free_kb"]),
        user=values["user"],
        workspace=workspace,
        workspace_total=int(values["ws_total"]),
    )


def _format_memory(limit: str, total_kb: str) -> str:
    if limit.isdigit() and int(limit) < _NO_LIMIT:
        return f"{_gib(int(limit))} (container limit)"
    if total_kb.isdigit():
        return f"{_gib(int(total_kb) * 1024)} (no container limit; machine total)"
    return "unknown"


def _format_kib(kb: str) -> str:
    return _gib(int(kb) * 1024) if kb.isdigit() else "unknown"


def _gib(nbytes: int) -> str:
    return f"{nbytes / 1024**3:.1f} GiB"


def render(env: Environment, cwd: str) -> str:
    """系统提示里 <environment> 段的内容。"""
    lines = [
        NON_INTERACTIVE,
        f"OS: {env.os} ({env.arch}), user {env.user}",
        f"CPU cores: {env.cpus}",
        f"Memory: {env.memory}",
        f"Free disk space in {cwd}: {env.disk_free}",
        "",
        f"Contents of {cwd} at session start, before any of your commands ran (up to {WORKSPACE_DEPTH} levels deep):",
    ]
    if not env.workspace:
        lines.append("(empty)")
    for kind, size, path in env.workspace:
        if kind == "d":
            lines.append(f"{path}/")
        elif kind == "l":
            lines.append(f"{path} (symlink)")
        else:
            lines.append(f"{path} ({_human(size)})")
    hidden = env.workspace_total - len(env.workspace)
    if hidden > 0:
        lines.append(f"... and {hidden} more entries not listed")
    return "\n".join(lines)


def _human(nbytes: int) -> str:
    if nbytes < 1024:
        return f"{nbytes} B"
    for unit in ("KiB", "MiB", "GiB"):
        nbytes /= 1024
        if nbytes < 1024 or unit == "GiB":
            return f"{nbytes:.1f} {unit}"
    raise AssertionError("unreachable")
