# Sandbench · AI Agent 沙箱与评测

Sandbench 为编程 Agent 提供两种容器沙箱。**本地 MCP 服务**让客户端在同一会话里反复修改文件、运行 Python、查询后台作业。**批量评测**为每道 Terminal-Bench 任务分配独立容器，记录工具调用、判分和轨迹审查结果。

![双会话隔离示例。A 和 B 在各自的容器里使用同名文件，A 把计算结果从 9 改为 27，B 仍得到 16。](docs/session-isolation.png)

## 快速开始

Sandbench 的 Python 包名为 `projectb`，命令和导入路径沿用该名称。

需要 Python 3.12 或更高版本、uv 和已启动的本机 Docker。无需模型密钥或题库。请从仓库根目录运行，使用空闲的本地 Docker 引擎。示例检测到已有 Sandbench 容器时会退出。

```bash
uv sync --locked --extra mcp
docker pull python:3.12-slim-bookworm
mkdir -p runs
demo=$(mktemp -d runs/demo.XXXXXX) &&
  uv run --locked --extra mcp python -m projectb.mcp_smoke --metrics "$demo/metrics.jsonl" --pool-size 2
```

[示例客户端](src/projectb/mcp_smoke.py) 经 stdio 启动独立服务。A 和 B 向同名文件写入不同输入，分别读回 9 和 16。A 把平方改成立方，后台运行后读回 27。B 无法查询 A 的作业，A 关闭后 B 仍能读到 16。客户端随后断开，检查 B 是否也已回收。

成功时最后一行以 `PASS: two isolated MCP sessions` 开头。示例会检查 `$demo/metrics.jsonl` 中的两条 `closed` 事件，关闭原因应分别为 `client` 和 `disconnect`。

[接入 MCP 客户端](docs/STEP9.md#接入外部-agent) · [配置 Direct OCI](docs/STEP10.md#oci-service) · [准备评测环境](docs/CLOUD.md)

## 执行与回收

```mermaid
flowchart TD
    T["Terminal-Bench 子集"] --> H["Harness · 并发、绑核、续跑"]
    H --> A["每题独立的 agent 会话"]
    A --> L["模型循环与工具调用"]
    L --> D["Docker 沙箱"]
    D -->|评测任务| V["判分脚本"]
    V --> R["轨迹审查与批次报告"]
    C["本地 MCP 客户端"] -->|stdio| S["会话管理 · 文件、作业、超时"]
    S --> P["按需创建或从预热池取箱"]
    P --> D
    P --> O["Direct OCI · runc / runsc"]
    D --> M["生命周期管理 · 关闭、失败重试、启动对账"]
    O --> M
```

- **评测**从 [harness.py](src/projectb/harness.py) 的批次调度进入 [tbench.py](src/projectb/tbench.py)。[模型循环](src/projectb/loop.py) 和 [会话层](src/projectb/session.py) 移植自 pi 的无界面核心（[上游 MIT 许可](LICENSE-pi)）。判分后再核查通过轨迹中的污染和作弊。
- **MCP** 由 [会话管理器](src/projectb/sandbox_sessions.py) 绑定会话、容器和作业。默认使用 Docker。可选的 [OCI 服务](src/projectb/oci_service.py) 仍靠 Docker 导出镜像模板，之后为每个会话挂载独立可写层。
- **崩溃恢复**由 [生命周期管理器](src/projectb/lifecycle.py) 协调。Docker 使用容器标签和锁文件，OCI 核对实例目录名、归属标记和目录锁。服务重启后清理孤儿资源，旧会话失效。

## 为什么只给短会话做预热

在 [602 次已判分的真实评测](docs/RESULTS.md)中，容器启动只占启动、Agent 执行和判分三段累计用时的约 **0.086%**。即使把启动时间降到零，节省的累计时间也很有限。批量评测因此继续按题启动 Docker 容器。

交互式会话里，用户发出第一条命令就要等容器就绪。为了比较同一延迟要求下能处理多少请求，项目在 MCP 服务上对比了预热后的 Docker 和 Direct OCI。

### 短会话的首响延迟

在同一台独占 Linux 主机上，客户端按计划时刻发起固定的 Python 计算。每档正反序各跑 45 秒，预热 2 个容器，8 个 worker，队列容量 4。首响从计划到达算到首次计算返回，包含排队、建箱和写入。模板准备和预热在计时窗口外。

| 后端 | 计划到达 / 秒 | 两轮成功数 / 计划数 | 成功请求首响 P99 |
|---|---:|---|---|
| Docker | 6 | 270/270、270/270 | 276、273 ms |
| Docker | 8 | 337/360、336/360 | 1641、1620 ms |
| OCI + runc | 14 | 630/630、630/630 | 259、263 ms |
| OCI + runc | 16 | 720/720、720/720 | 290、278 ms |

要求首响 P99 ≤ 500 ms、拒绝率 ≤ 1%、其他错误 ≤ 0.1% 且无残留。两轮都达标的最高实测档位为 **Docker 每秒 6 次、OCI + runc 每秒 16 次**。只测了表中的离散档位，无法据此推算长期容量或模型评测加速比。数据采自最近一轮回收修正前，见[实验过程与限制](docs/STEP10.md)和[逐轮 CSV](docs/step10-oci.csv)。

## 真实评测的通过率

[Terminal-Bench 2.0 的 67 题子集](docs/BENCHMARK.md)，Linux x86_64，8 核、并发 4，按题绑核，deepseek-flash low，最多 100 轮。下表只列相同评分口径的三轮结果。

| 版本 | 主要变化 | 各轮审查后通过数 / 已判分数 |
|---|---|---|
| v1 | 基线 | 51/67、45/67、47/67 |
| v2 | 重试、软超时转后台、环境感知、edit | 52/67、46/67、46/67 |
| v3 | 作业管理、工作区快照、移除 edit | 50/66、46/67、50/67 |

9 批共 602 次已判分尝试，脚本判通过 450 次，审查剔除 17 次，保留 433 次。v3 首批有一题判分中断，未补跑。v1 自身就有 6 题的轮间波动，现有数据不足以证明版本升级提高了通过率。详见[逐批结果与失败归因](docs/RESULTS.md)和[云端复现条件](docs/CLOUD.md)。

## 使用边界

- MCP 面向受信任的本地客户端，容器禁网，每会话 512 MiB，未给磁盘和日志总量设置硬配额。请勿直接开放给公网用户。
- Direct OCI 仅用于禁网 MCP 和压测，要求 Linux root、cgroup v2 和相应运行时。短会话压测只测了 runc 的容量。
- 真实评测需要联网和独立的主机隔离配置。仓库只保留子集清单、实验汇总和复现说明。题库原文、模型密钥和原始轨迹不随仓库分发。
