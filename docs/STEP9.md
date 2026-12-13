# Step 9：本地有状态 Python 沙箱

一个受信任的本地客户端经 **stdio** 连接一个服务进程。默认后端为 Docker，每个会话绑定一个容器、一张作业表和一把锁。没有 HTTP 端口、主机目录挂载、任意镜像参数或宿主机命令回退。容器内仍然能执行任意 Python，不能当作面向不可信用户的远程执行服务。

## Mac 上最短验收

在已安装 uv、已启动 Docker Desktop 的 Mac 上，从仓库根目录执行：

```bash
bash scripts/step8-9.sh --mac
```

不需要模型密钥。脚本检查 Docker 为本地 Unix socket，若已有 Sandbench 容器则停止，不自动清理其他工作。它在仓库的 .venv 中同步锁定的 MCP 可选依赖，跑会话单测和 SDK 进程测试，缺镜像时拉取官方 `python:3.12-slim-bookworm`。随后分两次启动服务，分别用冷启动和大小为 2 的预热池验收。两轮都会创建和删除短期容器。无需启动云主机。

预期 13 项测试通过，随后出现 `PASS: two isolated MCP sessions`（`pool=0`、`pool=2` 各一行），最后为 `PASS: local MCP verification only; no cloud or load test`。结果保存在输出中提示的 `runs/step9-local-*/` 下。若有残留，先用 `docker ps -a --filter label=projectb.owner` 查归属，不要无差别清理。

验证路径：[客户端](../src/projectb/mcp_smoke.py#L32)并行创建 A、B，写同名文件，分别计算 3² 和 4²。A 把代码改为后台计算 3³，B 查询 A 的作业应报错；A 读回 27 后关闭，B 仍读到 16。B 不主动关闭，依靠连接断开回收。验收既检查两条关闭记录，也检查 Docker 中无遗留。

## 接入外部 Agent

完成上述准备后，配置客户端以仓库为工作目录，使用绝对路径替换下面的示例路径。只把配置交给信任的本地客户端，不要对外代理该 stdio 进程。示例不含任何密钥。

```json
{
  "mcpServers": {
    "sandbench": {
      "command": "/absolute/path/sandbench/.venv/bin/python",
      "args": ["-m", "projectb.sandbox_mcp", "--pool-size", "0"]
    }
  }
}
```

让客户端执行：“新建会话，写一个 calc.py，把 3 的平方写到 result.txt。运行并读取。保持原会话，把程序改成立方再运行，读完结果后关闭。”工具依次为 `sandbox_create`、`sandbox_write`、`sandbox_run_python`、`sandbox_read`、`sandbox_close`；若收到 `job_id`，先用 `sandbox_job` 在原会话查看，单次可等待 0–30 秒。进程已退出时检查 `ok` 或作业 `exit_code`，不要把收到响应当成代码正确。

## 实现边界与精读

- [会话](../src/projectb/sandbox_sessions.py#L71)：每连接最多 8 个会话（在途创建、等待重试清理的会话也计数），不同会话并行，同会话前台调用串行。后台作业可与后续操作并发，调用方应等写操作完成再读文件。会话 ID 不跨连接复用。每会话最多记录 32 个后台作业。
- [文件与执行](../src/projectb/sandbox_sessions.py#L137)：单一文件名、UTF-8、每次不超过 64 KiB；默认禁网、512 MiB 内存，复用原有容器进程数限制。前台 60 秒转后台，单命令硬上限 120 秒；客户端也可主动转后台。没有给整个文件系统、日志总量或 CPU 设置独立硬配额。
- [回收](../src/projectb/sandbox_sessions.py#L181)：空闲 10 分钟后检查后台作业，仍在运行就保留，不消耗未读输出；每 10 秒扫描，1 小时会话寿命优先于后台任务，实际移除还需清理耗时。等锁时取消不影响当前调用；执行中取消则封闭该会话，在下一轮回收。主动关闭不接新调用，等当前调用结束后删除，失败交给下一轮和 [Step 8](../src/projectb/lifecycle.py#L198) 重试。正常 EOF 一并回收；被强杀则由后续启动按 owner 和文件锁对账，不恢复会话。Docker daemon 和拥有锁文件的用户必须匹配，不支持跨主机或多用户共享 daemon。
- [MCP 层](../src/projectb/sandbox_mcp.py#L21)只负责参数、stdio 和进程生命周期；不改 pi 移植的 agent loop、bash 执行或判分口径。指定 `--metrics <新文件>` 记录连接内序号、单调时钟、取箱与排队时长、命中、调用间隔、活跃数、失败种类和关闭原因；不记录会话密钥、文件名、代码和输出。`first_run_s` 从创建请求到首个 Python 调用返回，包含客户端写文件/停顿；转后台只表示作业已被接收，不能当作程序完成耗时。
- 不依赖 Docker 的 [跨进程测试](../tests/test_sandbox_mcp.py)只执行两份固定算术程序、用临时目录替代容器，真实使用官方 MCP SDK。它不能证明容器隔离、资源上限、真实后台进程交接或 Linux 性能。

## 同一次 Linux 开机验收

`bash scripts/step8-9.sh --plan` 仅查看计划。待有授权的空闲 Linux x86_64 主机，准备干净检出、本机 Docker、uv、`ubuntu:24.04` 和上述 Python 镜像；先 `uv sync --locked --extra mcp`，再手动 `bash scripts/step8-9.sh --run`。不会创建实例、调用模型、改防火墙、上传结果或自动关机。

1. **A：** Step 8 的 22 项定向检查，包括进程被终止、迟到容器、取消、超时、清理失败和续跑归档。真实 Docker 测试不能跳过。不是复现历史四任务异常，也不能据此宣称已查明 366 秒延迟根因。
2. **B：** 上述双会话冷/热验收；阶段间核查引擎为空，失败即停。
3. **C：** 复用现有 Docker 闭环基准，断网、每容器 512 MiB、每周期一条命令，对照池 0/2、并发 1/2，各档 10 秒。检查错误、补货失败和遗留。只验证负载通路，不能推出目标 P99 下的容量。Step 10 仍需根据真实交互，固定计划到达时刻，计入排队、拒绝、超时和未完成请求。

运行日志及分阶段产物保存在 `runs/step8-9-*/`。停止或释放主机前先保留产物。不要把 Mac 数据、Docker 生命周期吞吐和 MCP 首次响应时间放在同一条加速比里。
