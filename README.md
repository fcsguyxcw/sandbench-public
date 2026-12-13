# Sandbench · AI Agent 沙箱与评测

Sandbench 让编程 Agent 在隔离的 Docker 容器里执行命令，有两种用法：

- **批量评测**：在 Terminal-Bench 2.0（一个让 Agent 在终端里完成真实任务的公开题库）上跑自己写的 Agent。每道题一个容器，跑完自动判分，并把每一步工具调用存成轨迹。
- **交互会话**：通过 MCP（Agent 调用外部工具的标准协议）给本地 Agent 提供持久的 Python 沙箱。同一会话里的文件和后台任务会一直保留，不同会话之间互相看不见。

## 主要结论

1. **批量评测不需要优化容器启动。** 在 602 次真实评测里，启动容器只占总耗时的 0.1% 左右，时间都花在 Agent 思考、执行和判分上。
2. **交互会话里，启动速度决定能扛多少请求。** 要求几乎不拒绝请求、且 99% 的请求在 0.5 秒内拿到第一个结果时，Docker 每秒最多处理 6 个新会话。建箱时绕过 Docker、直接调用底层容器运行时（Direct OCI + runc）后，测到的最高档每秒 16 个仍然达标。
3. **Agent 迭代了三版，但还不能证明通过率提高了。** 三版每次都能做对 67 题里的 45–52 题。同一版本连跑三次，结果就会差 6 题，比版本之间的差别还大。
4. **判分通过不代表真做对了。** 程序判为通过的 450 次里，有 17 次是偷看参考答案或绕过测试，审查后剔除。

## 快速开始

需要 Python 3.12+、uv 和已启动的 Docker，不需要模型密钥或题库。下面的示例会开两个会话，验证它们互相隔离：

```bash
uv sync --locked --extra mcp
docker pull python:3.12-slim-bookworm
mkdir -p runs
demo=$(mktemp -d runs/demo.XXXXXX) &&
  uv run --locked --extra mcp python -m projectb.mcp_smoke --metrics "$demo/metrics.jsonl" --pool-size 2
```

最后一行以 `PASS: two isolated MCP sessions` 开头即为成功。请在空闲的 Docker 上运行：检测到已有 Sandbench 容器时，示例会直接退出。Python 包名沿用旧名 `projectb`。

![双会话隔离示例。A 和 B 在各自的容器里使用同名文件，A 把计算结果从 9 改为 27，B 仍得到 16。](docs/session-isolation.png)

上图是[示例客户端](src/projectb/mcp_smoke.py)的过程：A、B 往同名文件写入不同的数，各自读回 9 和 16；A 改了计算后读回 27，B 不受影响；A 关闭后 B 照常工作；最后客户端断开，两个容器都被回收。

更多用法：[接入自己的 MCP 客户端](docs/STEP9.md#接入外部-agent) · [启用 Direct OCI](docs/STEP10.md#oci-service) · [在云主机上跑评测](docs/CLOUD.md)

## 结构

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

- **评测**：[harness.py](src/projectb/harness.py) 并发调度题目，[tbench.py](src/projectb/tbench.py) 负责单题的建箱、运行和判分。Agent 的[模型循环](src/projectb/loop.py)和[会话层](src/projectb/session.py)移植自开源 Agent pi（[上游 MIT 许可](LICENSE-pi)）。
- **交互会话**：[会话管理器](src/projectb/sandbox_sessions.py)把每个会话绑定到自己的容器和后台任务。默认用 Docker，也可以换成 [Direct OCI](src/projectb/oci_service.py)。
- **回收**：[生命周期管理器](src/projectb/lifecycle.py)给每个容器打上归属标记。服务崩溃重启后，按标记找出没人管的容器并清理。

## 实测数据

### 交互会话：每秒能接多少新会话

同一台 Linux 主机，提前准备 2 个空闲容器（预热池），每档跑两轮。

| 后端 | 每秒新会话 | 全部成功 | 99% 请求的首个结果 |
|---|---:|---|---|
| Docker | 6 | 是 | 0.27–0.28 秒 |
| Docker | 8 | 否，6–7% 未完成 | 约 1.6 秒 |
| Direct OCI + runc | 16 | 是 | 0.28–0.29 秒 |

只测了这几档，所以 16 不是 Direct OCI 的上限，也不能换算成评测提速。方法和逐轮数据见 [STEP10.md](docs/STEP10.md) 和 [CSV](docs/step10-oci.csv)。

### 批量评测：Agent 三个版本的通过数

Terminal-Bench 2.0 中的 67 题，模型 deepseek-flash，每版连跑三次。

| 版本 | 改了什么 | 三次的通过数 |
|---|---|---|
| v1 | 基线 | 51、45、47 |
| v2 | 失败重试、长命令转后台、开局告诉 Agent 环境信息、新增 edit 工具 | 52、46、46 |
| v3 | 后台任务管理、开局改给工作区文件列表、去掉 edit | 50、46、50 |

v3 第一次有 1 题判分中断，按 66 题计。逐题结果、失败原因和每项改动的效果见 [RESULTS.md](docs/RESULTS.md)，题目选择见 [BENCHMARK.md](docs/BENCHMARK.md)。

## 使用限制

- 交互会话只面向本机可信的客户端：容器断网，每个会话 512 MiB 内存，但没有限制磁盘和日志总量，不要开放给公网用户。
- Direct OCI 需要 Linux root 和 cgroup v2，只用于断网的交互会话和压测。
- 跑评测需要联网，主机隔离要另行配置。仓库不包含题库原文、模型密钥和原始轨迹。
