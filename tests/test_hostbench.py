from pathlib import Path

import pytest

from projectb import hostbench


def test_run_measures_cpu_small_files_and_download(tmp_path: Path) -> None:
    blob = tmp_path / "blob"
    blob.write_bytes(b"x" * 100_000)
    bench = hostbench.run(tmp_path, cpu_bytes=8 * 1024 * 1024, small_files=50, url=blob.as_uri())
    assert bench["cpu_s"] > 0 and bench["small_files_s"] > 0 and bench["download_mbps"] > 0
    assert bench["download_url"] == blob.as_uri()
    assert list(tmp_path.iterdir()) == [blob]  # 小文件测完就删


def test_empty_download_fails_loud(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty body"):
        hostbench.run(tmp_path, cpu_bytes=1024 * 1024, small_files=1, url=empty.as_uri())
