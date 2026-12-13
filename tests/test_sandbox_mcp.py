"""真实 SDK + 独立 stdio 进程；仅用测试替身代替 Docker，绝不作为服务回退路径。"""
from __future__ import annotations

import asyncio
import base64
import functools
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("mcp")
from mcp import StdioServerParameters

from projectb import lifecycle, sandbox_mcp
from projectb.mcp_smoke import PROGRAM, SECOND, exercise
from projectb.sandbox import CommandBackgrounded, DockerSandbox, ExecResult
from projectb.sandbox_sessions import IMAGE, LIMITS


class FixtureBox(DockerSandbox):
    """只允许冒烟客户端的两份固定算术样例，解释器不执行来自工具的源码。"""

    def __init__(self, root: Path):
        super().__init__(root.name)
        self.root = root
        root.mkdir()

    async def write_file(self, path, data):
        self.root.joinpath(Path(path).name).write_bytes(data)

    async def run_internal(self, script, args):
        if args[0] in ("status", "wait"):
            output = await self.task
            encoded = base64.b64encode(output).decode()
            return 0, f"exited 0 {len(output)} 0 {encoded}\n".encode()
        return 0, self.root.joinpath(Path(args[0]).name).read_bytes()[:int(args[1])]

    async def exec(self, command, *, on_data, timeout, soft_timeout):
        if command != "cd /tmp/work && python -B ./calc.py" or timeout != 120:
            raise AssertionError("Unexpected command")
        # 只能选择固定内置常量，不读取或执行任意路径的代码。
        program = SECOND if soft_timeout == 0 else PROGRAM
        if (self.root / "calc.py").read_text() != program:
            raise AssertionError("Unexpected fixture")
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-S", "-B", "-c", program, cwd=self.root,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )

        async def run():
            out, err = await process.communicate()
            if process.returncode:
                raise RuntimeError(err.decode())
            return out

        if soft_timeout == 0:
            self.task = asyncio.create_task(run())
            raise CommandBackgrounded(pid=123, exec_id="fixed", output_path="out", exit_code_path="rc", seconds=.01)
        on_data(await run())
        return ExecResult(exit_code=0, output_path="out")

    async def remove(self):
        (self.root / "removed").touch()


def serve_fixture(root: Path) -> None:
    count = 0

    async def start(image, **kwargs):
        nonlocal count
        assert image == IMAGE and all(kwargs[k] == v for k, v in LIMITS.items())
        count += 1
        return FixtureBox(root / f"box{count}")

    async def docker(*args):
        if args[:2] == ("context", "inspect"):
            return 0, b"unix:///fixture\n", b""
        if args[:2] == ("image", "inspect"):
            return 0, b"fixture\n", b""
        raise AssertionError(args)

    lifecycle.list_owned = AsyncMock(return_value=[])
    DockerSandbox.start = staticmethod(start)
    sandbox_mcp._docker = docker
    sandbox_mcp.SandboxManager = functools.partial(lifecycle.SandboxManager, owner_dir=root / "owners")
    asyncio.run(sandbox_mcp.main())


@pytest.mark.parametrize("pool_size", [0, 2])
def test_stdio_with_fixed_python_fixtures(tmp_path, pool_size):
    metrics = tmp_path / "events.jsonl"
    args = [__file__, str(tmp_path), "--metrics", str(metrics), "--pool-size", str(pool_size)]
    server = StdioServerParameters(command=sys.executable, args=args)

    async def scenario():
        async with asyncio.timeout(30):
            await exercise(server)

    asyncio.run(scenario())
    log = metrics.read_text()
    records = [json.loads(line) for line in log.splitlines()]
    assert sorted(row["reason"] for row in records if row["event"] == "closed") == ["client", "disconnect"]
    assert [row["pool_hit"] for row in records if row["event"] == "created"] == [bool(pool_size)] * 2
    assert sum("first_run_s" in row for row in records) == 2
    assert not any(s in log for s in ("calc.py", "input.txt", "session_id", "result.txt", "from pathlib"))
    assert len(list(tmp_path.glob("box*/removed"))) == 2 + pool_size
    assert not list((tmp_path / "owners").glob("*.lock"))


@pytest.mark.parametrize("endpoint,host", [
    (b"ssh://remote", "unix:///fixture"),
    (b"unix:///fixture", "tcp://remote:2375"),
])
def test_remote_engine_rejected_before_image_or_container_commands(monkeypatch, endpoint, host):
    docker = AsyncMock(return_value=(0, endpoint, b""))
    monkeypatch.setattr(sandbox_mcp, "_docker", docker)
    monkeypatch.setenv("DOCKER_HOST", host)
    with pytest.raises(RuntimeError, match="local Docker"):
        asyncio.run(sandbox_mcp.check_local_engine())
    docker.assert_awaited_once()


if __name__ == "__main__":
    serve_fixture(Path(sys.argv.pop(1)))
