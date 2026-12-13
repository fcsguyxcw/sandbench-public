"""环境探测：解析、格式化、写进系统提示；以及在真容器里跑一遍探测脚本。"""

from __future__ import annotations

import asyncio
import shutil
import subprocess

import pytest

from projectb import environment
from projectb.sandbox import DockerSandbox
from projectb.system_prompt import build_system_prompt
from projectb.tools.bash import BASH_PROMPT_SNIPPET
from projectb.tools.jobs import JOB_PROMPT_SNIPPET


def probe_output(workspace: list[str], total: int | None = None, memory_limit: str = "2147483648") -> str:
    lines = [
        "os=Ubuntu 24.04.3 LTS",
        "arch=x86_64",
        "cpus=1",
        f"memory_limit={memory_limit}",
        "memory_total_kb=16384000",
        "disk_free_kb=52428800",
        "user=root",
        f"ws_total={len(workspace) if total is None else total}",
    ]
    lines += [f"ws={entry}" for entry in workspace]
    lines.append("probe_done=1")
    return "\n".join(lines) + "\n"


def test_parse_and_render() -> None:
    env = environment.parse_probe(
        probe_output(["d 4096 data", "f 1536 data/input.csv", "l 7 latest", "f 12 run.sh"], total=45)
    )
    text = environment.render(env, "/app")
    assert text.splitlines() == [
        environment.NON_INTERACTIVE,
        "OS: Ubuntu 24.04.3 LTS (x86_64), user root",
        "CPU cores: 1",
        "Memory: 2.0 GiB (container limit)",
        "Free disk space in /app: 50.0 GiB",
        "",
        "Contents of /app at session start, before any of your commands ran (up to 2 levels deep):",
        "data/",
        "data/input.csv (1.5 KiB)",
        "latest (symlink)",
        "run.sh (12 B)",
        "... and 41 more entries not listed",
    ]


def test_command_list_is_gone() -> None:
    # v3 删掉了“开局时有哪些常用命令”（作弊 3 → 7 的诱因，见 environment.py 文件头）
    text = environment.render(environment.parse_probe(probe_output([])), "/app")
    assert "curl" not in text and "Commands" not in text
    assert text.endswith("(up to 2 levels deep):\n(empty)")


def test_path_with_spaces_is_kept_whole() -> None:
    env = environment.parse_probe(probe_output(["f 3 my file.txt"]))
    assert env.workspace == [("f", 3, "my file.txt")]


@pytest.mark.parametrize("limit", ["max", "9223372036854771712"])  # cgroup v2 / v1 的“没有上限”
def test_no_memory_limit_falls_back_to_machine_total(limit: str) -> None:
    env = environment.parse_probe(probe_output([], memory_limit=limit))
    assert env.memory == "15.6 GiB (no container limit; machine total)"


def test_incomplete_probe_output_is_an_error() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        environment.parse_probe("os=Ubuntu\n")


def test_system_prompt_has_job_tool_working_rules_and_environment_after_cwd() -> None:
    prompt = build_system_prompt(
        tool_snippets={"bash": BASH_PROMPT_SNIPPET, "job": JOB_PROMPT_SNIPPET},
        cwd="/app",
        sections={"environment": "ENV"},
    )
    assert "- job: Wait for, inspect, or stop background jobs started by bash" in prompt
    assert "edit" not in prompt
    assert "- Use bash for file operations like ls, rg, find\n- Combine independent checks" in prompt
    assert "- As soon as you have a version that works, write it to the required output location" in prompt
    assert prompt.endswith("<cwd>\n/app\n</cwd>\n\n<environment>\nENV\n</environment>")


def test_probe_runs_in_a_real_container() -> None:
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("docker not available")

    async def go() -> environment.Environment:
        box = await DockerSandbox.start("ubuntu:24.04", cpuset=[0], memory_mb=512)
        try:
            chunks: list[bytes] = []
            setup = (
                "mkdir -p /app/a/b/c /app/.git/objects && cd /app && touch a/x a/b/deep a/b/c/deeper top"
                " .git/objects/o && for i in $(seq 1 50); do touch f$i; done"
            )
            await box.exec(setup, on_data=chunks.append)
            chunks.clear()
            await box.exec("cd /app && " + environment.probe_script(), on_data=chunks.append)
            return environment.parse_probe(b"".join(chunks).decode())
        finally:
            await box.remove()

    env = asyncio.run(go())
    assert env.cpus == "1"
    assert env.memory == "0.5 GiB (container limit)"
    paths = [p for _, _, p in env.workspace]
    # 两层：a、a/x、a/b 在，a/b/deep 不在；.git 列出但不进去
    assert paths[:4] == [".git", "a", "a/b", "a/x"]
    assert "a/b/deep" not in paths and not any(p.startswith(".git/") for p in paths)
    assert len(env.workspace) == environment.WORKSPACE_MAX_ENTRIES
    assert env.workspace_total == 5 + 50  # .git、a、a/b、a/x、top，加 f1..f50
