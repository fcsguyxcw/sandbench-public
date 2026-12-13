# Step 10 · 本地 MCP 开放环基线

基线不更换 Docker 后端，不接外部目标或用户命令。先通过 [Step 9](STEP9.md) 的真实 Docker 验收，再做这一步。默认每组 12 次，每秒 2 次，最多 2 个并发和 2 个排队名额；先冷启动，再用大小为 2 的预热池。正式 Linux 对照见下文。每次只在禁网容器中运行固定的 Python 平方计算并校验结果。

### Mac

启动 Docker Desktop，安装 uv，在仓库根目录运行。

```bash
uv run --locked --extra mcp python -m projectb.mcp_load --rate 2 --count 12
```

如果还没有 Step 9 镜像，先手动 `docker pull python:3.12-slim-bookworm`。单跑某一组用 `--mode cold` 或 `--mode warm`。看清两组报告的错误数，不以命令退出代替结果。

### 同一次已授权的 Linux 开机

在本分支干净检出、准备本地镜像与依赖后，先完成 `bash scripts/step8-9.sh --run` 的 A/B/C 验收，再在同一台空闲机器运行：

```bash
uv run --locked --extra mcp python -m projectb.mcp_load --rate 2 --count 12 --workers 2 --queue 2
```

不连接云 API、不启动主机、无模型调用。不能把 Mac 和 Linux 混成一组对照。

### 报表怎么读

产物位于 `runs/step10-*/`，每组一个 `report-*.json`、逐请求 `requests-*.jsonl` 和脱敏服务端 `server-*.jsonl`。所有请求时间相对该组开始时刻（单调时钟，秒）。

- 计划窗口为 count/rate，第 i 个请求按 i/rate 到达，与上一个是否完成无关。客户端最多同时接纳 workers + queue 条，满时立即拒绝；queue=0 表示不排队。offered_per_s 为计划速率；arrived_in_window_per_s 是窗口内实际尝试数除以窗口长度，包含被拒绝的尝试。
- ok、rejected、timeout、failed、unfinished 五项之和必须等于 count。timeout 从预定时刻算起（默认 10 秒，涵盖排队）。计划窗口结束再等 drain_s（默认 15 秒），届时未完成者记 unfinished，后续清理不改变该判定。发起成功但销毁失败不算 ok。
- 创建超时或排空截止后，客户端仍接收迟到的会话 ID 并立即关箱，不再写文件或执行程序。等待迟到响应和关箱共用 5 秒清理预算，期间仍占用 worker。清理超时计入 cleanup_errors，依靠 EOF 和下次对账兜底。若有残留则停止，不自动删除其他任务。
- first_command_ms 对 ok 样本按最近秩取 P50/P95/P99，分母为 n，无样本时为 null。延迟为 **首个 Python 响应时刻 − 计划到达时刻**，包括发起滞后、排队、创建、两次写文件和执行，不含销毁。ok_per_s 为成功且关箱数除以计划窗口与实际完成耗时（含排空）中的较大者。初始化与预热在窗口外。
- 上限：0.5–5 次/秒、每组 1–48 次、窗口不超过 60 秒、1–4 个 worker、0–8 个排队名额。单轮样本少，P99 常就是最大值；本工具验证测量方式，不证明生产容量或哪种策略更快。

## 2026-12-13 · Linux 正式开放环对照

**建议在禁网短会话中继续接入 Direct OCI，保留 Docker 默认路径。** 实验脚本已经通过真实 stdio MCP 服务调用两套后端。当时的 OCI 适配器只补了固定实验需要的写文件和池管理，仍需 root，模板仍依赖 Docker。后续服务版验收见文末。原实验未验证后台作业、读文件、取消、进程崩溃后的跨进程对账和隔离等价性。长任务 harness 暂无迁移依据。

独占 x86_64 Linux，8 vCPU，系统显示内存约 14 GiB，Docker 29.10.2，镜像 python:3.12-slim-bookworm（sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64）。同次开机先通过 Step 8 的 22 项检查、Step 9 双会话冷/热验收和闭环冒烟。源码基于 43d6e03 的临时快照，另加本次实验脚本。两端均用 runc、禁网、512 MiB。Docker 使用 systemd，Direct OCI 使用 cgroupfs、overlay volatile 关闭，比较的是部署组合，不能把全部增益归给单一组件。

### 方法和判定

- 8 个客户端 worker，默认 4 个排队名额，服务端最多 8 个会话。每次创建独立会话、写两个文件、执行 Python、核验 9、关箱。时限 10 秒，额外排空 15 秒。模板准备、暖池、首次发现工具在窗口外。沿用上文的首响与成功吞吐口径。
- 预先约定每轮首响 P99 ≤ 1000 ms，拒绝 ≤ 1%，超时、失败、未完成合计 ≤ 0.1%，清理错误和残留均为零。拒绝率按全部计划请求计算。P99 只统计成功样本。小样本零失败无法证明长期错误率低于 0.1%。
- 冷启动、池 2 × Docker、Direct OCI，各以 4、8、12、16、24、32 次/秒扫 15 秒，逐档交替顺序。随后固定池 2，关键档位正反序各跑 45 秒，10 和 20 次/秒各补测一次 30 秒。每轮都新建客户端和服务。短窗口用于选档，以重复验证为准。

![初筛曲线](step10-curve.svg)

| 池 2，计划到达/秒 | 成功/计划 | 成功吞吐/秒 | 首响 P99（ms） | 拒绝率 |
|---|---:|---:|---:|---:|
| Docker 6 | 270/270，270/270 | 5.98，5.98 | 275，273 | 0%，0% |
| Docker 8 | 310/360，340/360 | 6.68，7.39 | 2022，1547 | 13.89%，5.56% |
| Docker 10 | 234/300 | 7.55 | 1679 | 22.00% |
| Docker 12 | 337/540，346/540 | 7.33，7.49 | 1850，1784 | 37.59%，35.93% |
| OCI 12 | 540/540，540/540 | 11.93，11.94 | 280，252 | 0%，0% |
| OCI 16 | 720/720，720/720 | 15.91，15.91 | 284，287 | 0%，0% |
| OCI 20 | 585/600 | 19.22 | 529 | 2.50% |

共 48 组（含冒烟、过载与补测），13,308 次计划请求，10,033 次成功，3,275 次拒绝，无超时、失败、未完成或检查到的残留。不同负载的总拒绝数不用于估算日常拒绝率。每轮核验创建与关闭事件、Docker 容器、OCI 目录、挂载和父 cgroup。

**重复达标的最高实测档位为 Docker 6、OCI 16 次/秒**，两者相差约 2.67 倍。没有测遍中间档，也没有做长时间稳定性测试。Docker 补测每秒 6 次，冷启动与预热正反序各 45 秒，冷启动 P99 为 408、406 ms。另测池内两个待命容器，两个后端最后一个样本的 cgroup memory.current 合计均为 880 KiB，约 5 秒内 usage_usec 未增加。该数值排除了宿主守护进程、模板和根文件系统的额外成本。

每秒 8 次时 Docker 预热初筛 120/120，但两轮长窗口均未达标。每秒 12 次时，Docker 仅命中 140/337、148/346，取箱 P99 833、863 ms，客户端排队 P99 833、746 ms。OCI 两轮全部命中，取箱 P99 均不足 0.1 ms。同期宿主盘忙碌占比 Docker 83–85%，OCI 4–12%。这些指标支持继续排查创建和补货时的磁盘竞争，各段分位数不能相加。OCI 在每秒 20 次时首响仍很快，拒绝率已超标。

### 背压、恢复与长会话

池 2，按每秒 4 次持续 5 秒、48 次持续 5 秒、4 次持续 10 秒，共 300 次。仅改客户端队列。恢复时间从降载算到首个连续 8 次均成功且各自首响 ≤ 1 秒的序列起点，分辨率 250 ms。

| 后端 | 排队名额 | 成功 | 拒绝 | P99（ms） | 恢复（秒） |
|---|---:|---:|---:|---:|---:|
| Docker | 0 | 108 | 192 | 1110 | 0.50 |
| Docker | 4 | 113 | 187 | 1771 | 1.50 |
| OCI | 0 | 155 | 145 | 362 | 0.25 |
| OCI | 4 | 160 | 140 | 634 | 0.25 |

这次强突发下排队仅多完成 5 次，代价是更长的尾延迟。首响优先时建议队满立即拒绝、突发场景优先验证零排队。每种策略只跑一次，不能断言零排队对平稳流量也更优。

长会话取自 Step 9 一条真实轨迹的三个间隔（6.683、7.067、7.040 秒），首次响应后分别等待并重复固定计算。每 3 秒到达一次，时限 30 秒，排空 32 秒。两组均成功 12/12。Docker 与 OCI 首响中位数为 250、210 ms，含关箱的整段中位数为 21.511、21.475 秒。该回放只模拟思考间隔，不代表真实模型或完整评测收益。

### 复现

同一独占 Linux 主机按上文准备并通过 A/B/C 后运行。仅在全新实验目录运行，各阶段拒绝覆盖已有结果。独立实验脚本使用固定档位和本机 stdio，原 mcp_load 命令的限制不变。

```bash
set -e
for stage in pilot curve verify profiles lower; do
  .venv/bin/python scripts/step10.py "$stage"
done
.venv/bin/python scripts/step10_report.py runs
```

原始请求、主机采样和脱敏事件留在本机 runs 下。逐组结果见 [CSV](step10-summary.csv)。lag99 和 wait99 分别为发起滞后和成功请求排队 P99（ms）。idle_available_mib 为窗口前主机可用内存，不能当作池的内存成本。

<a id="oci-service"></a>
## Step 10.5 · 可选的 Direct OCI 后端

默认使用 Docker。OCI 只用于可信本地客户端的禁网 Python 会话。需要独占 Linux、root、cgroup v2 的 memory 和 pids 控制器、可挂载 overlayfs 的文件系统，以及本地 Docker Engine 和已拉取的固定镜像。启动时用 Docker 导出模板，逐会话通过 runc 或 runsc 操作。不得把 root stdio 服务暴露为公共执行入口。联网评测仍走 Docker。

以下三条命令任选一条，使用已有 MCP 客户端连接 stdio。六个工具和参数保持原样。

```bash
.venv/bin/python -m projectb.sandbox_mcp --pool-size 2
.venv/bin/python -m projectb.sandbox_mcp --backend oci --runtime runc --pool-size 2
.venv/bin/python -m projectb.sandbox_mcp --backend oci --runtime runsc --pool-size 2
```

OCI 省略运行时时选 runc。runsc 需要完整发行包，包括配套的 gvisor-bin。运行时缺失直接报错。会话按镜像共享只读基础层，每箱单独挂载可写层。后台命令沿用进程组、日志和退出码协议，空闲检查由会话层负责。

服务持有 /var/lib/projectb/oci 下各自实例目录的独占锁。新服务仅对账匹配实例名和 owner 标记、能取得锁的目录，使用标记里的运行时恢复。先删除容器并确认状态与子 cgroup 消失，再卸载 rootfs。runsc 曾在 state/null-netns 叠挂两个 nsfs，退出时按实际挂载逐层卸载。未知挂载或清理失败应保留现场报告错误。Docker 模板同时按标签和名称查找，按 ID 删除。独立压测的 /var/tmp 不参与 MCP 恢复。恢复只回收资源，不恢复用户会话。

### 2026-12-13 验收

同一台独占 Linux，runc 1.5.3、runsc release-20261207.4。先在干净的测试环境运行以下命令。真实测试会创建沙箱并模拟一个测试子进程被 SIGKILL。测试目录不得有其他实例。service 阶段按正反顺序各跑一轮，保留原始记录，不覆盖旧目录。

```bash
PROJECTB_OCI_TEST=1 .venv/bin/python -m pytest -q tests/test_oci*.py tests/test_recovery.py tests/test_sandbox_sessions.py tests/test_sandbox_mcp.py tests/test_pool.py tests/test_docker_sandbox.py tests/test_lifecycle.py
.venv/bin/python scripts/step10.py service
.venv/bin/python scripts/step10_report.py runs
```

91 项通过。两种运行时均通过冷启动和预热双会话读写、后台任务隔离、主动关闭和断开回收。runc 另测超时、取消、内存和 PID 限制、仅有回环接口、文件复制，以及崩溃后清除孤儿且不影响存活实例。未验证宿主断电、所有创建阶段的崩溃或多租户安全性。

[复测数据](step10-oci.csv)沿用开放环口径，固定预热 2、worker 8、队列 4，每轮 45 秒。OCI 使用 runc。目标首响 P99 ≤ 500 ms、拒绝率 ≤ 1%、其他错误 ≤ 0.1%、无残留。CSV 的 passed 沿用原 Step 10 的 1 秒门槛，两种门槛对此批判定相同。

| 后端和计划到达/秒 | 成功/计划 | 首响 P99（ms） | 成功关箱/秒 |
|---|---:|---:|---:|
| Docker 6 | 270/270，270/270 | 276，273 | 5.98，5.98 |
| Docker 8 | 337/360，336/360 | 1641，1620 | 7.30，7.27 |
| OCI 14 | 630/630，630/630 | 259，263 | 13.92，13.92 |
| OCI 16 | 720/720，720/720 | 290，278 | 15.91，15.90 |

两轮通过的最高实测档位之比为 16/6，约 2.67 倍。未测精确极限、长期可靠性或 runsc 容量。模板和预热在窗口外。初版实验和服务版分批运行，不能把几毫秒的差值解释成生命周期管理的成本。

### 验收后的回收修正

Mac 离线回归覆盖了意外文件和最终删目录失败时保留 owner、递归清理前拒绝未知挂载，以及创建失败后在回滚期间取消。回滚和线程中的目录清理结束后才向外传递取消，避免退出对账同时清理同一目录。单箱回滚有 30 秒超时，已开始的文件系统操作仍需等线程结束。上面的 Linux 功能与性能数据采自这些修正之前，尚未在 Linux 复测。
