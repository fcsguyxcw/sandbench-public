#!/usr/bin/env bash
# 同一台已获授权的专用 Linux 主机，按 A → B → C 串行验收。默认只打印计划。
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# == 0 || "$1" == --plan ]]; then
  echo 'Local Docker Desktop: bash scripts/step8-9.sh --mac (MCP tests and smoke only)'
  echo 'A: Step 8 Docker lifecycle, timeout, cancellation, failed-run evidence'
  echo 'B: Step 9 stdio MCP smoke, cold vs warm (pool 2), check zero leftovers'
  echo 'C: Docker closed-loop sanity only, concurrency 1 and 2, 10 s per level'
  echo 'Run only on an idle dedicated Linux host: bash scripts/step8-9.sh --run'
  exit 0
fi
image=python:3.12-slim-bookworm
check_engine() {
  local endpoint
  endpoint=$(docker context inspect --format '{{.Endpoints.docker.Host}}')
  [[ $endpoint == unix://* && ( -z "${DOCKER_HOST:-}" || "${DOCKER_HOST:-}" == unix://* ) ]] || {
    echo 'Use a local Docker engine' >&2; exit 1;
  }
  docker version --format '{{.Server.Version}}'
}
smoke() {
  local size
  for size in 0 2; do
    "$py" -m projectb.mcp_smoke --pool-size "$size" --metrics "$out/mcp-$size.jsonl"
  done
}
py=.venv/bin/python
if [[ $# == 1 && "$1" == --mac ]]; then
  check_engine
  containers=$(docker ps -aq --filter label=projectb.owner)
  [[ -z "$containers" ]] || { echo 'Existing Sandbench containers; inspect before retrying' >&2; exit 1; }
  uv sync --locked --extra mcp
  "$py" -m pytest -q --tb=short tests/test_sandbox_sessions.py tests/test_sandbox_mcp.py
  docker image inspect "$image" --format '{{.Id}}' >/dev/null 2>&1 || docker pull "$image"
  mkdir -p runs
  out=$(mktemp -d runs/step9-local-XXXXXX)
  echo "Artifacts: $out"
  smoke
  echo 'PASS: local MCP verification only; no cloud or load test'
  exit 0
fi
[[ $# == 1 && "$1" == --run ]] || { echo 'Expected --plan, --mac or --run' >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'Expected Linux x86_64' >&2; exit 1; }
"$py" -c 'import mcp, pytest, projectb.sandbox_mcp'
dirty=$(git status --porcelain)
[[ -z "$dirty" ]] || { echo 'Use a clean checkout' >&2; exit 1; }
check_engine
idle() {
  local containers
  containers=$(docker ps -aq) || return 1
  [[ -z "$containers" ]] || { echo 'Expected an empty dedicated Docker engine; inspect manually' >&2; exit 1; }
}
idle
out="runs/step8-9-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p runs
mkdir "$out"
echo "Artifacts: $out"
exec > >(tee "$out/run.log") 2>&1
git rev-parse HEAD
docker image inspect --format '{{.Id}}' ubuntu:24.04 "$image"
echo 'A: reliability'
"$py" -m pytest -q --tb=short --junitxml="$out/step8.xml" \
  tests/test_recovery.py \
  tests/test_lifecycle.py::test_restart_removes_containers_of_a_killed_run_but_not_of_a_live_one \
  tests/test_lifecycle.py::test_late_docker_container_is_collected_without_touching_healthy_one \
  tests/test_lifecycle.py::test_idle_sandbox_is_reclaimed_and_later_calls_fail_loudly \
  tests/test_docker_sandbox.py::test_timeout_kills_the_whole_process_group_inside_the_container \
  tests/test_docker_sandbox.py::test_cancellation_also_kills_the_command \
  tests/test_harness.py::test_resume_archives_each_failure_without_overwriting
"$py" - "$out/step8.xml" <<'PY'
import sys
from xml.etree import ElementTree
root = ElementTree.parse(sys.argv[1])
if not root.findall(".//testcase") or root.findall(".//skipped"):
    sys.exit("No test run or skipped Step 8 checks")
PY
idle
echo 'B: local MCP client'
smoke
idle
echo 'C: bounded baseline, not a capacity claim'
for size in 0 2; do
  "$py" -m projectb.stress --backend docker --image "$image" --network none --memory-mb 512 \
    --pool-size "$size" --duration 10 --max-concurrency 2 --execs 1 --no-bench --out "$out/load-$size"
  idle
  "$py" - "$out/load-$size" <<'PY'
import json, sys
from pathlib import Path
report, = Path(sys.argv[1]).glob("*/stress.json")
r = json.loads(report.read_text())
if r["leaked_containers"] or r["leaked_uncleaned"] or [l["concurrency"] for l in r["levels"]] != [1, 2]:
    sys.exit("Leak or incomplete load check")
for level in r["levels"]:
    if not level["ok"] or level["errors"] or level.get("pool", {}).get("refill_errors"):
        sys.exit("Errors in load check")
PY
done
echo "All three stages passed. Keep $out before releasing the host."
