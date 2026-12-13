"""从 Step 10 逐请求记录复核汇总、导出 CSV 和容量曲线。"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path


def pct(values, p):
    return sorted(values)[math.ceil(len(values) * p / 100) - 1] if values else None


def analyze(path):
    data = json.loads(path.read_text())
    plan, summary = data["plan"], data["summary"]
    folder = path.parent
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    samples = json.loads((folder / "host.json").read_text())
    n = len(rows)
    counts = Counter(r["outcome"] for r in rows)
    if (not (folder / "closed").exists() or counts != Counter(summary["counts"])
            or n != round(plan["seconds"] * plan["rate"]) or summary["cleanup_errors"]):
        raise ValueError(path)
    good = [r for r in rows if r["outcome"] == "ok"]
    if any(r["cleanup"] != "ok" for r in good):
        raise ValueError(path)
    latency = [(r["first_return_s"] - r["planned_s"]) * 1000 for r in good]
    delays = [(r["arrived_s"] - r["planned_s"]) * 1000 for r in rows if r["arrived_s"] is not None]
    wait = [(r["started_s"] - r["arrived_s"]) * 1000 for r in good]
    p99 = pct(latency, 99)
    other = n - counts["ok"] - counts["rejected"]
    passed = bool(p99 is not None and p99 <= 1000 and counts["rejected"] <= .01*n and other <= .001*n)
    recovery = ""
    if plan.get("profile") == "burst":
        # 降载后首次连续 8 个请求全部成功且首响在 1 s 内，以首个请求的计划时刻为准。
        tail = [r for r in rows if r["planned_s"] >= 10]
        recovery = next((r["planned_s"] - 10 for i, r in enumerate(tail[:-7])
                         if all(t["outcome"] == "ok" and t["first_return_s"] - t["planned_s"] <= 1
                                for t in tail[i:i+8])), ">8")
    cpu = [list(map(int, s[2].split()[1:9])) for s in (samples[1], samples[-1])]
    diff = [b-a for a, b in zip(*cpu)]
    disks = [s[3] for s in (samples[1], samples[-1])]
    disk_pct = None
    if all(disks):
        start, stop = [int(lines[0].split()[12]) for lines in disks]
        disk_pct = round((stop - start) / (samples[-1][0] - samples[1][0]) / 10, 1)
    events = [json.loads(line) for line in (folder / "server.jsonl").read_text().splitlines()]
    starts = Counter(r["seq"] for r in events if r["event"] == "created")
    closes = Counter(r["seq"] for r in events if r["event"] == "closed")
    if starts != closes or any(r["event"].endswith("_failed") for r in events):
        raise ValueError(f"Invalid session lifecycle: {path}")
    acquire = [r["acquire_s"] * 1000 for r in events if r["event"] == "created"]
    return dict(stage=folder.parent.name, name=folder.name, backend=plan["backend"], pool=plan["pool"],
                queue=plan["queue"], rate=plan["rate"], n=n, **summary["counts"],
                throughput=round(summary["ok_per_s"], 2), reject_pct=round(100*counts["rejected"]/n, 2),
                **{f"p{p}": round(pct(latency, p), 2) if latency else None for p in (50, 95, 99)},
                lag99=round(pct(delays, 99), 2), wait99=round(pct(wait, 99), 2) if wait else None,
                hits=summary["pool_hits"], cpu_busy_pct=round(100*(1-(diff[3]+diff[4])/sum(diff)), 1),
                disk_busy_pct=disk_pct, acquire99=round(pct(acquire, 99), 2) if acquire else None,
                idle_available_mib=samples[1][1]//1024, recovery_s=recovery, passed=passed)


def plot(rows):
    colors = ["#1d4ed8", "#0891b2", "#9d174d", "#ea580c"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="420" viewBox="0 0 960 420">',
           '<rect width="960" height="420" fill="white"/><g font-size="14" font-family="sans-serif" fill="#172a40">']
    groups = {}
    for r in rows:
        if r["stage"] == "curve":
            groups.setdefault((r["backend"], r["pool"]), []).append(r)
    for i, (backend, pool) in enumerate(sorted(groups)):
        svg.append(f'<text x="{60+i*210}" y="32" fill="{colors[i]}">{backend.upper()} · 池 {pool}</text>')
    for x, metric, title, top in [(60, "throughput", "成功关箱 / 秒", 32), (535, "p99", "首条命令 P99 / ms", 2000)]:
        svg.append(f'<text x="{x}" y="72">{title}</text>')
        for i in range(5):
            y = 340 - 60*i
            svg.append(f'<path d="M{x} {y}h384" stroke="#d5dde4"/><text x="{x-8}" y="{y+4}" text-anchor="end">{top*i//4}</text>')
        for rate in (4, 8, 12, 16, 24, 32):
            svg.append(f'<text x="{x+rate*12}" y="362" text-anchor="middle">{rate}</text>')
        for i, key in enumerate(sorted(groups)):
            points = []
            for r in sorted(groups[key], key=lambda r: r["rate"]):
                a, b = x+r["rate"]*12, 340-240*r[metric]/top
                points.append(f"{a},{b}")
                fill = colors[i] if r["passed"] else "white"
                svg.append(f'<circle cx="{a}" cy="{b}" r="4" stroke="{colors[i]}" stroke-width="2" fill="{fill}"/>')
            svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[i]}" stroke-width="1.7"/>')
    svg.append('<text x="480" y="400" text-anchor="middle">计划到达 / 秒　·　实心达标，空心未达标　·　每档 15 秒初筛</text></g></svg>')
    return "\n".join(svg)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    stages = ("pilot", "curve", "verify", "profiles", "lower", "service")
    rows = [analyze(p) for stage in stages for p in sorted((root / stage).glob("*/report.json"))]
    if not rows:
        raise ValueError("No Step 10 reports")
    with (root / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (root / "curve.svg").write_text(plot(rows))
