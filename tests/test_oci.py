"""裁剪版 Direct OCI 沙箱（oci.py）的单元测试。

真实挂载 overlay 和调用 runc / runsc 需要 Linux root，在云主机上验证；
这里测纯函数（config.json 清理、mount 参数、runtime 参数、containerd 路径查找、runsc state 文件发现）
以及 start 失败和卸载失败时的回滚保护。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from projectb import oci
from projectb.sandbox import SandboxError


def _sample_docker_config() -> dict:
    return {
        "ociVersion": "1.0.2-dev",
        "process": {
            "terminal": True,
            "user": {"uid": 0, "gid": 0},
            "args": ["sh"],
            "env": ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"],
            "cwd": "/",
        },
        "root": {"path": "/var/lib/docker/overlay2/abc/merged", "readonly": True},
        "hostname": "oldhost",
        "hooks": {"prestart": [{"path": "/usr/bin/dockerd"}]},
        "annotations": {"io.kubernetes.cri.container-type": "container"},
        "mounts": [
            {"destination": "/proc", "type": "proc", "source": "proc"},
            {"destination": "/dev", "type": "tmpfs", "source": "tmpfs"},
            {
                "destination": "/etc/resolv.conf",
                "type": "bind",
                "source": "/var/lib/docker/containers/deadbeef/resolv.conf",
                "options": ["rbind", "rprivate"],
            },
            {
                "destination": "/dev/shm",
                "type": "bind",
                "source": "/var/lib/docker/containers/deadbeef/mounts/shm",
                "options": ["rbind", "rprivate"],
            },
            {
                "destination": "/run/secrets",
                "type": "bind",
                "source": "/run/docker/netns/deadbeef",
                "options": ["rbind"],
            },
        ],
        "linux": {
            "cgroupsPath": "system.slice:docker:deadbeef",
            "resources": {
                "memory": {"limit": 2147483648, "swap": 2147483648},
                "pids": {"limit": 4096},
            },
            "namespaces": [
                {"type": "pid"},
                {"type": "network", "path": "/var/run/docker/netns/deadbeef"},
                {"type": "ipc", "path": "/proc/1234/ns/ipc"},
                {"type": "mount"},
            ],
            "seccomp": {"defaultAction": "SCMP_ACT_ERRNO"},
        },
    }


def test_sanitize_config_strips_docker_paths_and_preserves_resources() -> None:
    raw = _sample_docker_config()
    cfg = oci.sanitize_config(raw, container_id="pb-1234567890abcdef", cgroup_prefix="/projectb-oci-run1")

    assert raw["root"]["path"] == "/var/lib/docker/overlay2/abc/merged"
    assert cfg["root"] == {"path": "rootfs", "readonly": False}
    assert cfg["hostname"] == "pb-123456789"
    assert cfg["process"]["terminal"] is False
    assert cfg["process"]["args"] == ["sleep", "infinity"]
    assert cfg["process"]["env"] == raw["process"]["env"]
    assert "hooks" not in cfg
    assert "annotations" not in cfg

    dests = [m["destination"] for m in cfg["mounts"]]
    assert dests == ["/proc", "/dev", "/dev/shm"]
    shm = [m for m in cfg["mounts"] if m["destination"] == "/dev/shm"][0]
    assert shm["type"] == "tmpfs"

    assert cfg["linux"]["namespaces"] == [
        {"type": "pid"},
        {"type": "network"},
        {"type": "ipc"},
        {"type": "mount"},
    ]
    assert cfg["linux"]["cgroupsPath"] == "/projectb-oci-run1/pb-1234567890abcdef"
    assert ":" not in cfg["linux"]["cgroupsPath"]
    assert cfg["linux"]["resources"] == raw["linux"]["resources"]
    assert cfg["linux"]["seccomp"] == raw["linux"]["seccomp"]


def test_sanitize_config_adds_network_namespace_if_missing() -> None:
    raw = {"process": {}, "mounts": [], "linux": {"namespaces": [{"type": "pid"}]}}
    cfg = oci.sanitize_config(raw, container_id="pb-abc")
    assert {"type": "network"} in cfg["linux"]["namespaces"]


def test_runtime_base_args_adds_network_none_only_for_runsc() -> None:
    root = Path("/tmp/state")
    assert oci.runtime_base_args("runc", root) == ["runc", "--root", "/tmp/state"]
    assert oci.runtime_base_args("/usr/bin/runc", root) == ["/usr/bin/runc", "--root", "/tmp/state"]
    assert oci.runtime_base_args("runsc", root) == ["runsc", "--root", "/tmp/state", "--network=none"]
    assert oci.runtime_base_args("/usr/bin/runsc", root) == ["/usr/bin/runsc", "--root", "/tmp/state", "--network=none"]


def test_overlay_mount_args_volatile_flag() -> None:
    low, up, work, rootfs = Path("/a/low"), Path("/a/up"), Path("/a/work"), Path("/a/rootfs")
    off = oci.overlay_mount_args(low, up, work, rootfs, volatile=False)
    on = oci.overlay_mount_args(low, up, work, rootfs, volatile=True)
    assert off == ["mount", "-t", "overlay", "overlay", "-o", "lowerdir=/a/low,upperdir=/a/up,workdir=/a/work", "/a/rootfs"]
    assert on == ["mount", "-t", "overlay", "overlay", "-o", "lowerdir=/a/low,upperdir=/a/up,workdir=/a/work,volatile", "/a/rootfs"]


def test_find_containerd_config_direct_and_glob(tmp_path: Path) -> None:
    cid = "a" * 64
    direct = tmp_path / "io.containerd.runtime.v2.task" / "moby" / cid / "config.json"
    direct.parent.mkdir(parents=True)
    direct.write_text("{}")
    assert oci.find_containerd_config(cid, (tmp_path,)) == direct

    direct.unlink()
    daemon = tmp_path / "daemon" / "io.containerd.runtime.v2.task" / "moby" / cid / "config.json"
    daemon.parent.mkdir(parents=True)
    daemon.write_text("{}")
    assert oci.find_containerd_config(cid, (tmp_path, tmp_path / "daemon")) == daemon

    daemon.unlink()
    with pytest.raises(FileNotFoundError, match=cid):
        oci.find_containerd_config(cid, (tmp_path, tmp_path / "daemon"))


def test_extract_state_cids_handles_runc_dirs_and_runsc_sandbox_state_files(tmp_path: Path) -> None:
    state = tmp_path / "state"
    bundles = tmp_path / "bundles"
    (state / "pb-runc1").mkdir(parents=True)
    (state / "pb-runsc1_sandbox:pb-runsc1.state").write_text("{}")
    (state / "pb-runsc2.state").write_text("{}")
    (state / "unrelated.lock").write_text("")
    (bundles / "pb-bundleonly").mkdir(parents=True)
    assert oci.extract_state_cids(state, bundles) == {"pb-runc1", "pb-runsc1", "pb-runsc2", "pb-bundleonly"}


def test_is_mountpoint_decodes_mountinfo_escapes_and_fails_closed(tmp_path: Path) -> None:
    spaced = tmp_path / "dir with space" / "rootfs"
    spaced.mkdir(parents=True)
    real = str(spaced.resolve()).replace(" ", r"\040")
    mi = tmp_path / "mountinfo"
    mi.write_text(f"42 1 0:55 / {real} rw,relatime - overlay overlay rw\n")
    assert oci.is_mountpoint(spaced, mountinfo_path=mi) is True
    assert oci.is_mountpoint(tmp_path / "other", mountinfo_path=mi) is False
    # mountinfo 不存在时保守返回 True，防止误删仍挂载的目录
    assert oci.is_mountpoint(spaced, mountinfo_path=tmp_path / "missing") is True


def test_oci_manager_uses_isolated_subdir_and_preserves_existing_files(tmp_path: Path) -> None:
    existing = tmp_path / "keep-me.txt"
    existing.write_text("important")
    mgr = oci.OciManager("ubuntu:24.04", memory_mb=512, work_dir=tmp_path)
    assert mgr.work_dir.parent == tmp_path
    assert mgr.work_dir.name == f"projectb-oci-{mgr.run_id}"
    mgr.work_dir.mkdir()
    mgr.bundles_dir.mkdir()
    asyncio.run(mgr.__aexit__(None, None, None))
    assert existing.read_text() == "important"
    assert not mgr.work_dir.exists()


def test_oci_manager_start_rolls_back_and_keeps_bundle_if_umount_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = oci.OciManager("ubuntu:24.04", memory_mb=512, runtime="runc", volatile=True, work_dir=tmp_path)
    mgr.lower_dir.mkdir(parents=True)
    mgr.bundles_dir.mkdir(parents=True)
    mgr.state_root.mkdir(parents=True)
    mgr._template = _sample_docker_config()

    cmds: list[tuple[str, ...]] = []

    async def fake_run_cmd(*args: str, check: bool = True) -> tuple[int, bytes, bytes]:
        cmds.append(args)
        if args[0] == "umount":
            return 1, b"", b"target is busy"
        return 0, b"", b""

    async def fake_detached(*args: str, err_log: Path) -> None:
        cmds.append(args)
        raise SandboxError("runc create failed")

    monkeypatch.setattr(oci, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(oci, "_run_detached_cmd", fake_detached)
    monkeypatch.setattr(oci, "is_mountpoint", lambda p: True)

    with pytest.raises(SandboxError, match="runc create failed"):
        asyncio.run(mgr.start("ubuntu:24.04", memory_mb=512, network="none"))

    # mount -> create (fail) -> delete --force -> umount (busy)，因为仍在挂载，bundle 目录必须保留
    assert cmds[0][0] == "mount" and ",volatile" in cmds[0][5]
    assert cmds[1][3] == "create"
    assert cmds[2][3] == "delete"
    assert cmds[3][0] == "umount"
    assert len(list(mgr.bundles_dir.iterdir())) == 1


def test_oci_manager_rejects_non_none_network(tmp_path: Path) -> None:
    mgr = oci.OciManager("ubuntu:24.04", memory_mb=512, work_dir=tmp_path)
    mgr._template = _sample_docker_config()
    with pytest.raises(ValueError, match="--network none"):
        asyncio.run(mgr.start("ubuntu:24.04", memory_mb=512, network="bridge"))
