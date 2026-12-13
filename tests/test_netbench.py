"""独立 netns / veth 建删小基准（netbench.py）的单元测试。"""

from __future__ import annotations

import asyncio

import pytest

from projectb import netbench


def test_batch_scripts_and_ip_allocation() -> None:
    host_script = netbench.host_create_batch("ns1", "pbnb-1", "vh1", "vn1")
    assert "link add vh1 type veth peer name vn1" in host_script
    assert "link set vh1 master pbnb-1 up" in host_script
    assert "link set vn1 netns ns1" in host_script

    ns_script = netbench.ns_create_batch("vn1", "198.18.0.2/16", "198.18.0.1")
    assert "link set lo up" in ns_script
    assert "addr add 198.18.0.2/16 dev vn1" in ns_script
    assert "link set vn1 up" in ns_script
    assert "route add default via 198.18.0.1" in ns_script

    assert netbench.ip_for_index(0) == "198.18.0.2/16"
    assert netbench.ip_for_index(254) == "198.18.1.0/16"


def test_check_route_overlap_catches_shorter_equal_and_more_specific_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_ok(*args: str, **kwargs) -> tuple[int, bytes, bytes]:
        return 0, b"default via 10.0.0.1 dev eth0\n10.0.0.0/16 dev eth0 proto kernel\n", b""

    monkeypatch.setattr(netbench, "_ip", fake_ok)
    asyncio.run(netbench._check_route_overlap())

    for route in (
        b"198.18.0.0/15 dev eth1 proto kernel\n",
        b"198.18.0.0/16 dev eth1 proto kernel\n",
        b"198.18.0.0/24 dev eth1 proto kernel\n",
    ):
        async def fake_overlap(*args: str, _r: bytes = route, **kwargs) -> tuple[int, bytes, bytes]:
            return 0, _r, b""

        monkeypatch.setattr(netbench, "_ip", fake_overlap)
        with pytest.raises(RuntimeError, match="overlapping 198.18.0.0/16"):
            asyncio.run(netbench._check_route_overlap())


def test_cleanup_leaked_reports_delete_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_ip(*args: str, **kwargs) -> tuple[int, bytes, bytes]:
        if args == ("netns", "list"):
            return 0, b"pbnb-abcd-111111\n", b""
        if args == ("netns", "del", "pbnb-abcd-111111"):
            return 1, b"", b"Device or resource busy"
        if args == ("-o", "link", "show"):
            return 0, b"12: pabcdh111111@if11: <BROADCAST>\n", b""
        if args == ("link", "del", "pabcdh111111"):
            return 0, b"", b""
        return 0, b"", b""

    monkeypatch.setattr(netbench, "_ip", fake_ip)
    ns_n, veth_n, failures = asyncio.run(netbench._cleanup_leaked("abcd"))
    assert (ns_n, veth_n) == (0, 1)
    assert len(failures) == 1 and "pbnb-abcd-111111" in failures[0]


def test_one_cycle_cleans_up_netns_and_veth_on_error_and_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []

    async def fake_ip_error(*args: str, stdin_text: str | None = None, check: bool = True) -> tuple[int, bytes, bytes]:
        calls.append(args)
        if args == ("-batch", "-"):
            raise RuntimeError("veth boom")
        return 0, b"", b""

    monkeypatch.setattr(netbench, "_ip", fake_ip_error)
    rec = asyncio.run(netbench.one_cycle("pbnb-abcd", "abcd", 1))
    assert "error" in rec and "veth boom" in rec["error"]
    assert calls[0][:2] == ("netns", "add")
    assert calls[1] == ("-batch", "-")
    assert calls[2][:2] == ("netns", "del")
    assert calls[3][:2] == ("link", "del")

    calls.clear()

    async def fake_ip_cancel(*args: str, stdin_text: str | None = None, check: bool = True) -> tuple[int, bytes, bytes]:
        calls.append(args)
        if args == ("-batch", "-"):
            raise asyncio.CancelledError()
        return 0, b"", b""

    monkeypatch.setattr(netbench, "_ip", fake_ip_cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(netbench.one_cycle("pbnb-abcd", "abcd", 1))
    assert calls[2][:2] == ("netns", "del")
    assert calls[3][:2] == ("link", "del")


def test_render_report_formats_levels() -> None:
    report = netbench.render_report(
        {
            "platform": "Linux-x86_64",
            "duration_s": 30,
            "git": {"commit": "abc123", "dirty": False},
            "stop_reason": "reached --max-concurrency 4",
            "knee": 2,
            "levels": [
                {
                    "concurrency": 1,
                    "ok": 100,
                    "errors": 0,
                    "throughput_per_min": 200.0,
                    "create_s": {"p50": 0.02, "p99": 0.05, "max": 0.08},
                    "remove_s": {"p50": 0.01, "p99": 0.03, "max": 0.04},
                    "host": {"cpu_busy_pct": {"mean": 12.0, "max": 18.0}, "iowait_pct": {"mean": 0.0, "max": 0.0}},
                    "error_examples": [],
                }
            ],
        }
    )
    assert "# netns / veth 建删小基准" in report
    assert "198.18.0.0/16" in report
    assert "| 1 | 100 | 0 | 200.0 | 0.020 / 0.050 | 0.010 / 0.030 | 12 / 18 | 0 |" in report
