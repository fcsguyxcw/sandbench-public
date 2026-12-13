"""主机基准：每批开跑前测一次宿主机的 CPU、磁盘和下载速度，写进 batch.json。

为什么要有：v3 的三批跑在一台更慢的主机上（判分秒 1,624 → 2,752，判分里 uv 本地安装的中位数 0.011 → 0.026 秒），
工具秒和 agent 秒因此没法和 v2 比，事后只能拿判分日志间接推断（docs/RESULTS.md 的“v3 改动归因”）。
有了这三个数，跨批次比耗时前先对一眼：相差明显的批次，耗时不能直接比。

三项都在宿主机上、开跑前（没有题在跑）测，各取 3 次的中位数：
- cpu_s：单线程对 1 GiB 数据算 sha256 的秒数（判分和编译这类本地计算的代理）；
- small_files_s：建 2,000 个 4 KiB 小文件再删掉的秒数（对应 uv / pip 装包这类大量小文件的写入，v3 慢得最明显的就是它）；
- download_mbps：下载一个固定文件的速度（apt 和 pip 下载的代理）。文件是 Ubuntu 24.04 发行时冻结的 main 仓库索引，
  内容和大小不再变；更新进 noble-updates，不进这里。

测不出来（比如下载失败）就抛错，不开跑：题目本身也要联网，网络不通时跑下去也是白跑。
"""

from __future__ import annotations

import hashlib
import statistics
import tempfile
import time
import urllib.request
from pathlib import Path

DOWNLOAD_URL = "http://archive.ubuntu.com/ubuntu/dists/noble/main/binary-amd64/Packages.gz"
REPEATS = 3
CPU_BYTES = 1024 * 1024 * 1024
SMALL_FILES = 2000
SMALL_FILE_BYTES = 4096
DOWNLOAD_TIMEOUT_S = 60.0


def _cpu_seconds(total: int) -> float:
    chunk = b"\x5a" * (1024 * 1024)
    h = hashlib.sha256()
    started = time.perf_counter()
    for _ in range(total // len(chunk)):
        h.update(chunk)
    h.hexdigest()
    return time.perf_counter() - started


def _small_files_seconds(directory: Path, count: int) -> float:
    payload = b"\0" * SMALL_FILE_BYTES
    with tempfile.TemporaryDirectory(dir=directory) as d:
        started = time.perf_counter()
        for i in range(count):
            (Path(d) / f"f{i}").write_bytes(payload)
        for i in range(count):
            (Path(d) / f"f{i}").unlink()
        return time.perf_counter() - started


def _download_mbps(url: str) -> float:
    started = time.perf_counter()
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as resp:
        size = len(resp.read())
    seconds = time.perf_counter() - started
    if size == 0:
        raise RuntimeError(f"host bench: {url} returned an empty body")
    return size / 1e6 / seconds


def run(directory: Path, *, cpu_bytes: int = CPU_BYTES, small_files: int = SMALL_FILES, url: str = DOWNLOAD_URL) -> dict:
    """在 directory 所在的磁盘上测。返回值原样写进 batch.json 的 host_bench。"""
    median = lambda f: statistics.median(f() for _ in range(REPEATS))  # noqa: E731
    return {
        "cpu_s": round(median(lambda: _cpu_seconds(cpu_bytes)), 3),
        "small_files_s": round(median(lambda: _small_files_seconds(directory, small_files)), 3),
        "download_mbps": round(median(lambda: _download_mbps(url)), 2),
        "download_url": url,
    }
