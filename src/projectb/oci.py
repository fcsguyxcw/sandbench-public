"""裁剪版 Direct OCI 沙箱（内部实验记录 第 7 步）：绕过 dockerd / containerd，直接调用 runc / runsc。

供禁网 MCP 和压测使用。压测把“控制面（dockerd / containerd）持久化开销”和“运行时隔离开销”正交拆开：
- 用 Docker 为同一镜像生成的 OCI `config.json` 作模板，rootfs 用 `docker export` 导出；
- 每个周期自己挂一层 overlayfs（支持对比 `volatile` 开和关），调用 `<runtime> create / start / exec / delete`；
- 两侧都用 `--network none`，保持只有一个变量（网络建删开销另由 `projectb.netbench` 单独测）。

暂不做：完整网络栈和接入 harness、静态 PID 1 常驻 exec 代理、动态 CPU 租约。
只在 Linux root 下运行（挂载 overlay、创建 cgroup 和运行 runc / runsc 都需要 root）。
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import os
import re
import secrets
import shutil
import sys
import uuid
from pathlib import Path
from types import TracebackType

from .sandbox import (
    PIDS_LIMIT,
    ProcessSandbox,
    SandboxError,
    _docker,
    _kill_client,
)

CONTAINERD_ROOTS = (
    Path("/run/containerd"),
    Path("/var/run/containerd"),
    Path("/run/docker/containerd"),
    Path("/var/run/docker/containerd"),
    Path("/run/docker/containerd/daemon"),
    Path("/var/run/docker/containerd/daemon"),
)
CGROUP_V2_ROOT = Path("/sys/fs/cgroup")
_DOCKER_MOUNT_PREFIXES = ("/var/lib/docker/", "/run/docker/", "/var/run/docker/")
_DEFAULT_SHM_MOUNT = {
    "destination": "/dev/shm",
    "type": "tmpfs",
    "source": "shm",
    "options": ["nosuid", "noexec", "nodev", "mode=1777", "size=65536k"],
}


def runtime_base_args(runtime: str, state_root: Path) -> list[str]:
    """构建 runc / runsc 的公共前置参数。runsc 显式加 --network=none，与 Docker --network none 对齐。"""
    args = [runtime, "--root", str(state_root)]
    if Path(runtime).name == "runsc":
        args.append("--network=none")
    return args


def overlay_mount_args(
    lower_dir: Path, upper_dir: Path, work_dir: Path, rootfs_dir: Path, *, volatile: bool
) -> list[str]:
    opts = f"lowerdir={lower_dir},upperdir={upper_dir},workdir={work_dir}"
    if volatile:
        opts += ",volatile"
    return ["mount", "-t", "overlay", "overlay", "-o", opts, str(rootfs_dir)]


def find_containerd_config(container_id: str, search_roots: tuple[Path, ...] = CONTAINERD_ROOTS) -> Path:
    """定位 Docker 运行中容器在 containerd 下的 OCI config.json（兼容独立 containerd 与 dockerd exec-root）。"""
    for root in search_roots:
        direct = root / "io.containerd.runtime.v2.task" / "moby" / container_id / "config.json"
        if direct.is_file():
            return direct
        if root.is_dir():
            for match in sorted(root.glob(f"*/moby/{container_id}/config.json")):
                if match.is_file():
                    return match
    raise FileNotFoundError(
        f"cannot find containerd config.json for container {container_id} under {', '.join(str(p) for p in search_roots)}"
    )


def sanitize_config(raw: dict, *, container_id: str, cgroup_prefix: str = "/projectb-oci") -> dict:
    """把 Docker 生成的 OCI config.json 清理成可独立运行的模板。

    清理项：
    - root.path 改为相对路径 "rootfs"，readonly=False；
    - 去掉指向 /var/lib/docker/ 或 /run/docker/ 的 bind mount（模板容器删掉后这些宿主路径就不存在了），补上 tmpfs /dev/shm；
    - 去掉 namespace 里 Docker 建好的 path（如 /var/run/docker/netns/...），让运行时为每个容器新建空命名空间；
    - cgroupsPath 改为预先建好的本轮专用父 cgroup 下的子路径（cgroupfs 格式，避免 runsc 并发删共享父 cgroup 争抢）；
    - 保留 Docker 生成的 env、cwd、capabilities、maskedPaths、readonlyPaths、linux.resources（memory / pids）和 seccomp。
    """
    cfg = copy.deepcopy(raw)
    cfg["root"] = {"path": "rootfs", "readonly": False}
    cfg["hostname"] = container_id[:12]
    cfg.pop("hooks", None)
    cfg.pop("annotations", None)

    process = cfg.setdefault("process", {})
    process["terminal"] = False
    process["args"] = ["sleep", "infinity"]

    mounts = []
    has_shm = False
    for m in cfg.get("mounts", []):
        src = str(m.get("source") or "")
        if any(src.startswith(prefix) for prefix in _DOCKER_MOUNT_PREFIXES):
            continue
        if m.get("destination") == "/dev/shm":
            has_shm = True
        mounts.append(m)
    if not has_shm:
        mounts.append(copy.deepcopy(_DEFAULT_SHM_MOUNT))
    cfg["mounts"] = mounts

    linux = cfg.setdefault("linux", {})
    namespaces = []
    has_network = False
    for ns in linux.get("namespaces", []):
        cleaned = {"type": ns["type"]}
        if cleaned["type"] == "network":
            has_network = True
        namespaces.append(cleaned)
    if not has_network:
        namespaces.append({"type": "network"})
    linux["namespaces"] = namespaces
    linux["cgroupsPath"] = f"{cgroup_prefix.rstrip('/')}/{container_id}"
    return cfg


def extract_state_cids(state_root: Path, bundles_dir: Path | None = None) -> set[str]:
    """收集残留容器 id：runc 在 state_root 下建 <cid> 目录，runsc 写 <cid>_sandbox:<sid>.state（或 <cid>.state）文件。"""
    cids: set[str] = set()
    if state_root.is_dir():
        for entry in state_root.iterdir():
            name = entry.name
            if entry.is_dir():
                cids.add(name)
            elif name.endswith(".state"):
                stem = name[: -len(".state")]
                cids.add(stem.split("_sandbox:", 1)[0])
    if bundles_dir is not None and bundles_dir.is_dir():
        for entry in bundles_dir.iterdir():
            if entry.is_dir():
                cids.add(entry.name)
    return cids


def _unescape_mountinfo(field: str) -> str:
    """解码 /proc/self/mountinfo 里的八进制转义（如空格 \\040、制表符 \\011）。"""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def is_mountpoint(path: Path, *, mountinfo_path: Path = Path("/proc/self/mountinfo")) -> bool:
    """检查 path 当前是否仍是挂载点；无法读取 mountinfo 时保守返回 True，防止误删挂载目录。"""
    if not mountinfo_path.is_file():
        return True
    target = os.path.realpath(path)
    for line in mountinfo_path.read_text(errors="replace").splitlines():
        fields = line.split()
        if len(fields) >= 5 and _unescape_mountinfo(fields[4]) == target:
            return True
    return False


def _setup_parent_cgroup(cgroup_prefix: str, *, cgroup_root: Path = CGROUP_V2_ROOT) -> Path | None:
    """预先建好本轮专用的父 cgroup 并打开 memory/pids/cpu 子树控制。

    runsc 会把自己新建的父 cgroup 记为自有资源，删除容器时顺带删除父目录；并发压测下
    其他容器还在运行时，这会导致删容器重试约 5 秒后报错。提前建好父目录可避免该争抢。
    """
    if not (cgroup_root / "cgroup.controllers").is_file():
        return None
    parent = cgroup_root / cgroup_prefix.lstrip("/")
    parent.mkdir(parents=True, exist_ok=True)
    controllers_file = parent / "cgroup.controllers"
    subtree_file = parent / "cgroup.subtree_control"
    if controllers_file.is_file() and subtree_file.is_file():
        avail = set(controllers_file.read_text().split())
        wanted = [f"+{c}" for c in ("cpu", "memory", "pids") if c in avail]
        if wanted:
            with contextlib.suppress(OSError):
                subtree_file.write_text(" ".join(wanted))
    return parent


async def _wait_cleanup(coro):
    # shield 只保护子任务。外层取消时也必须等清理结束，避免退出对账重复处理同一资源。
    task = asyncio.create_task(coro)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            cancelled = error
    task.result()
    if cancelled is not None:
        raise cancelled


async def _run_cmd(*args: str, check: bool = True) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await proc.communicate()
    except asyncio.CancelledError:
        await _wait_cleanup(_kill_client(proc))
        raise
    rc = proc.returncode if proc.returncode is not None else -1
    if check and rc != 0:
        raise SandboxError(f"{' '.join(args[:3])} failed ({rc}): {stderr.decode(errors='replace').strip()}")
    return rc, stdout, stderr


async def _run_detached_cmd(*args: str, err_log: Path) -> None:
    """运行会派生驻留子进程（sleep infinity）的 OCI 命令（create / start）。

    不能把 stdout/stderr 接到 PIPE 再 communicate()：容器的 init 进程会继承这两个 fd，
    导致管道写端永远不关、communicate() 永久卡住。stderr 重定向到普通文件既不阻塞又能拿到报错。
    """
    with open(err_log, "wb") as err_f:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=err_f,
        )
        try:
            rc = await proc.wait()
        except asyncio.CancelledError:
            await _wait_cleanup(_kill_client(proc))
            raise
    if rc != 0:
        msg = err_log.read_text(errors="replace").strip() if err_log.exists() else ""
        raise SandboxError(f"{' '.join(args[:3])} failed ({rc}): {msg}")


async def _export_rootfs(container_id: str, lower_dir: Path) -> None:
    """docker export <cid> | tar -xf - -C <lower_dir> --numeric-owner（并发读两边 stderr 防堵管）。"""
    lower_dir.mkdir(parents=True, exist_ok=True)
    export_p = await asyncio.create_subprocess_exec(
        "docker", "export", container_id,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    tar_p = await asyncio.create_subprocess_exec(
        "tar", "-xf", "-", "-C", str(lower_dir), "--numeric-owner",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    assert export_p.stdout is not None and export_p.stderr is not None
    assert tar_p.stdin is not None and tar_p.stderr is not None

    tar_broken = False

    async def pump() -> None:
        nonlocal tar_broken
        assert export_p.stdout is not None and tar_p.stdin is not None
        try:
            while chunk := await export_p.stdout.read(256 * 1024):
                tar_p.stdin.write(chunk)
                await tar_p.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            # tar 提前退出导致断管：立刻停掉 docker export，防止剩余输出把管道写满导致永久卡住。
            tar_broken = True
            with contextlib.suppress(ProcessLookupError):
                export_p.kill()
        finally:
            with contextlib.suppress(Exception):
                tar_p.stdin.close()

    try:
        _, export_err, tar_err = await asyncio.gather(pump(), export_p.stderr.read(), tar_p.stderr.read())
        await asyncio.gather(export_p.wait(), tar_p.wait())
    except BaseException:
        try:
            await _wait_cleanup(_kill_client(export_p))
        finally:
            await _wait_cleanup(_kill_client(tar_p))
        raise
    if tar_p.returncode != 0:
        raise SandboxError(f"tar extract failed ({tar_p.returncode}): {tar_err.decode(errors='replace').strip()}")
    if not tar_broken and export_p.returncode != 0:
        raise SandboxError(f"docker export failed ({export_p.returncode}): {export_err.decode(errors='replace').strip()}")


class OciSandbox(ProcessSandbox):
    """一个直接由 runc / runsc 管理的轻量容器。"""

    def __init__(self, container_id: str, *, runtime: str, state_root: Path, bundle_dir: Path):
        super().__init__(container_id)
        self.runtime = runtime
        self.state_root = state_root
        self.bundle_dir = bundle_dir
        self.rootfs_dir = bundle_dir / "rootfs"

    def _base(self) -> list[str]:
        return runtime_base_args(self.runtime, self.state_root)

    def _exec_args(self, interactive: bool) -> list[str]:
        return [*self._base(), "exec", self.container_id]

    async def remove(self) -> None:
        # delete --force 会杀掉 init 进程并清掉 OCI 状态和子 cgroup。
        await _run_cmd(*self._base(), "delete", "--force", self.container_id)
        # 正常 umount（不用 -l）：volatile 关闭时这里会触发内核同步，正是要测的删容器开销。
        await _run_cmd("umount", str(self.rootfs_dir))
        await asyncio.to_thread(shutil.rmtree, self.bundle_dir)


class OciManager:
    """准备 OCI 模板（config.json + lowerdir rootfs）并管理 Direct OCI 沙箱的生命周期。

    总是在 parent_dir 下建本次运行独占的子目录 `projectb-oci-<run_id>`，退出时只删这个子目录，
    不会误删用户 `--oci-dir` 里原有的文件。
    """

    def __init__(
        self,
        image: str,
        *,
        memory_mb: int,
        runtime: str = "runc",
        volatile: bool = False,
        work_dir: Path | None = None,
    ):
        self.image = image
        self.memory_mb = memory_mb
        self.runtime = runtime
        self.volatile = volatile
        self.parent_dir = work_dir or Path("/var/tmp")
        self._set_paths(uuid.uuid4().hex[:12])

    def _set_paths(self, run_id: str) -> None:
        self.run_id = run_id
        self.work_dir = self.parent_dir / f"projectb-oci-{self.run_id}"
        self.lower_dir = self.work_dir / "lower"
        self.bundles_dir = self.work_dir / "bundles"
        self.state_root = self.work_dir / "state"
        self.cgroup_prefix = f"/projectb-oci-{self.run_id}"
        self._parent_cgroup: Path | None = None
        self._template: dict | None = None
        self._live: set[OciSandbox] = set()

    async def __aenter__(self) -> OciManager:
        if not Path("/proc/stat").exists():
            raise RuntimeError("Direct OCI backend requires Linux")
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            raise RuntimeError("Direct OCI backend requires root (run with sudo)")
        if shutil.which(self.runtime) is None:
            raise RuntimeError(f"OCI runtime {self.runtime!r} not found in PATH")
        self._make_directory()
        try:
            self.bundles_dir.mkdir()
            self.state_root.mkdir()
            self._parent_cgroup = _setup_parent_cgroup(self.cgroup_prefix)
            await self._prepare_template()
        except BaseException as exc:
            try:
                await self._failed_setup()
            except Exception as cleanup_error:
                exc.add_note(f"OCI setup cleanup failed: {cleanup_error}")
            raise
        return self

    async def _failed_setup(self):
        if self._parent_cgroup is not None:
            self._parent_cgroup.rmdir()
        await asyncio.to_thread(shutil.rmtree, self.work_dir)

    def _make_directory(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=False, mode=0o700)

    async def _prepare_template(self) -> None:
        """起一个临时 Docker 容器导出 rootfs 并读取 Docker 生成的 OCI config.json，随即删掉临时容器。"""
        tpl_name = f"projectb-oci-tpl-{self.run_id}"
        args = [
            "run", "-d",
            "--name", tpl_name,
            "--label", f"projectb.oci.template={self.run_id}",
            "--network", "none",
            "--pids-limit", str(PIDS_LIMIT),
            "--memory", f"{self.memory_mb}m",
            "--memory-swap", f"{self.memory_mb}m",
            "--entrypoint", "sleep",
            self.image, "infinity",
        ]
        try:
            _, stdout, _ = await _docker(*args)
            cid = stdout.decode().strip()
            cfg_path = find_containerd_config(cid)
            self._template = json.loads(cfg_path.read_text())
            await _export_rootfs(cid, self.lower_dir)
        finally:
            await _wait_cleanup(self._remove_template())

    async def _remove_template(self):
        # 即使 run 超时也按归属查找，绝不能按冲突的名字删除其他容器。
        _, out, _ = await _docker("ps", "-aq", "--no-trunc", "--filter", f"label=projectb.oci.template={self.run_id}",
                                  "--filter", f"name=^/projectb-oci-tpl-{self.run_id}$")
        for cid in out.decode().split():
            rc, _, err = await _docker("rm", "-f", cid, check=False)
            if rc and b"No such container:" not in err:
                raise SandboxError(f"docker rm {cid} failed ({rc}): {err.decode(errors='replace').strip()}")

    async def _rollback_bundle(self, cid: str, bundle_dir: Path, runtime: str) -> bool:
        """按实际资源状态回滚单个容器（不依赖布尔标志）；确认删除成功、cgroup 已清且已卸载后才删 bundle。"""
        base = runtime_base_args(runtime, self.state_root)
        del_rc, _, del_err = await _run_cmd(*base, "delete", "--force", cid, check=False)
        del_msg = del_err.decode(errors="replace").strip().lower()
        not_found = "does not exist" in del_msg or "not found" in del_msg
        delete_failed = del_rc != 0 and not not_found
        state_remains = cid in extract_state_cids(self.state_root)
        child_cgroup = (self._parent_cgroup / cid) if self._parent_cgroup is not None else None
        cgroup_remains = child_cgroup is not None and child_cgroup.exists()
        if delete_failed or state_remains or cgroup_remains:
            return False
        rootfs = bundle_dir / "rootfs"
        still_mounted = False
        if rootfs.is_dir():
            await _run_cmd("umount", str(rootfs), check=False)
            still_mounted = is_mountpoint(rootfs)
        ok = not still_mounted
        if ok and bundle_dir.exists():
            await _wait_cleanup(asyncio.to_thread(shutil.rmtree, bundle_dir))
        return ok

    async def start(
        self,
        image: str,
        *,
        memory_mb: int | None = None,
        runtime: str | None = None,
        network: str | None = None,
    ) -> OciSandbox:
        assert self._template is not None, "OciManager.start called outside `async with`"
        if image != self.image or (memory_mb is not None and memory_mb != self.memory_mb):
            raise ValueError("OciManager only supports the single prepared (image, memory_mb) template")
        if network not in (None, "none"):
            raise ValueError(f"Direct OCI backend only supports --network none, got {network!r}")
        rt = runtime or self.runtime
        cid = f"pb-{secrets.token_hex(8)}"
        bundle_dir = self.bundles_dir / cid
        upper = bundle_dir / "upper"
        work = bundle_dir / "work"
        rootfs = bundle_dir / "rootfs"
        upper.mkdir(parents=True)
        work.mkdir()
        rootfs.mkdir()

        cfg = sanitize_config(self._template, container_id=cid, cgroup_prefix=self.cgroup_prefix)
        (bundle_dir / "config.json").write_text(json.dumps(cfg))

        base = runtime_base_args(rt, self.state_root)
        try:
            await _run_cmd(*overlay_mount_args(self.lower_dir, upper, work, rootfs, volatile=self.volatile))
            await _run_detached_cmd(*base, "create", "--bundle", str(bundle_dir), cid, err_log=bundle_dir / "create.err")
            await _run_detached_cmd(*base, "start", cid, err_log=bundle_dir / "start.err")
        except BaseException:
            # 超时或取消可能发生在 mount/create 已生效、客户端尚未返回时：一律按实际状态回滚。
            await _wait_cleanup(self._rollback_bundle(cid, bundle_dir, rt))
            raise

        box = OciSandbox(cid, runtime=rt, state_root=self.state_root, bundle_dir=bundle_dir)
        self._live.add(box)
        return box

    async def remove(self, box: OciSandbox) -> None:
        self._live.discard(box)
        await box.remove()

    async def cleanup_leaked(self) -> tuple[int, list[str]]:
        """清掉任何建或删失败后残留的容器和挂载点，返回 (发现的残留总数, 未能清理干净的容器 id 列表)。"""
        cids = extract_state_cids(self.state_root, self.bundles_dir)
        failed: list[str] = []
        for cid in sorted(cids):
            ok = await self._rollback_bundle(cid, self.bundles_dir / cid, self.runtime)
            if not ok:
                failed.append(cid)
        if cids:
            print(f"cleaned up {len(cids) - len(failed)}/{len(cids)} leaked OCI container(s)", file=sys.stderr, flush=True)
        if failed:
            print(
                f"WARNING: failed to clean up OCI container(s): {', '.join(failed)} (kept under {self.bundles_dir})",
                file=sys.stderr,
                flush=True,
            )
        return len(cids), failed

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        for box in list(self._live):
            with contextlib.suppress(Exception):
                await self.remove(box)
        await self.cleanup_leaked()
        if self._parent_cgroup is not None:
            try:
                self._parent_cgroup.rmdir()
            except OSError as e:
                print(f"WARNING: failed to remove parent cgroup {self._parent_cgroup}: {e}", file=sys.stderr, flush=True)
        # 只有 state 和 bundles 都没有残留时才删本轮工作目录，避免删掉仍存活的运行时状态或仍挂载的 overlay。
        has_leftover = bool(extract_state_cids(self.state_root, self.bundles_dir))
        if not has_leftover and self.work_dir.exists():
            await asyncio.to_thread(shutil.rmtree, self.work_dir, True)
