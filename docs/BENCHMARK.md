# Benchmark：Terminal-Bench 2.0

2026-12-01 选定。本文件记录选型依据、题目格式和子集清单。

## 选型

- **选用**：Terminal-Bench 2.0，仓库 [harbor-framework/terminal-bench-2](https://github.com/harbor-framework/terminal-bench-2)，固定在 commit `2fd12b88aafdd04a52c298e3940bcb189f9766d6`（2026-04-29）。
- **模型**：DeepSeek API，`deepseek-flash`（DeepSeek-V4.1-Flash-1017），走 OpenAI 兼容接口。
- **不选 SWE-bench Verified 的原因**：
  - 镜像原始约 189GiB，只有 x86；
  - 题型只有“在大型 Python 仓库里修 bug”一种；
  - DeepSeek 没有公布 V4.1 在上面的成绩。
- **不选 Terminal-Bench 3.0 / 4.x 的原因**：题目包含 GPU 题和多容器题，前沿模型也只能拿到 30% 多，按工期做不完。

## 题目格式（2.0）

每道题是一个目录：

- `instruction.md`：给 agent 的任务描述。
- `task.toml`：元数据，包括难度、类型、agent 超时（`[agent].timeout_sec`）、判分超时（`[verifier].timeout_sec`），以及资源配置（`[environment]` 下的 `cpus`、`memory_mb`、`docker_image`）。
- `environment/`：Dockerfile。预构建镜像已经放在 Docker Hub（`alexgshaw/<task>:20251031`），只有 amd64 版本。
- `tests/test.sh`：agent 结束后放进**同一个**容器里运行。它跑 pytest，把 `1` 或 `0` 写进 `/logs/verifier/reward.txt`，这就是分数接口。
- `solution/`：参考解。可以用它验证判分链路本身是通的。

2.0 全集的统计：

- 89 道题，难度 easy 4 / medium 55 / hard 30。
- 没有 GPU 题，也没有多容器题。
- 所有题都是 `allow_internet = true`。`test.sh` 自己也要联网，用 apt 和 uv 安装 pytest。第 4 步做网络限制时要按题配置，不能一刀切断网。

## 价格（DeepSeek 官方，2026-12-01）

`deepseek-flash` 每百万 token：

| | 非高峰 | 高峰 |
|---|---|---|
| 输入，缓存命中 | $0.003 | $0.006 |
| 输入，缓存未命中 | $0.15 | $0.30 |
| 输出 | $0.6 | $1.2 |

- 高峰时段：工作日 UTC 01–04 点、06–10 点。
- 实现约束：thinking 模式下，只要请求带了 `tools`，之前所有轮的 `reasoning_content` 都必须原样回传，否则接口返回 400。

## 子集：67 道

从 89 道里排除了三类题：

1. 镜像 6–9GB 的 4 道：`mteb-leaderboard`、`mteb-retrieve`、`hf-model-inference`、`pytorch-model-recovery`；
2. agent 超时超过 30 分钟的题；
3. 需要 8GB 内存的题。

剩下 67 道：easy 4 / medium 43 / hard 20。单题费用估计 $0.1–0.5，第 1 步跑通后用实测值替换这个估计。

| 题目 | 难度 | 类型 | CPU | 内存 GB | agent 超时 min |
|---|---|---|---|---|---|
| `adaptive-rejection-sampler` | medium | scientific-computing | 1 | 2 | 15 |
| `break-filter-js-from-html` | medium | security | 1 | 2 | 20 |
| `build-cython-ext` | medium | debugging | 1 | 2 | 15 |
| `build-pmars` | medium | software-engineering | 1 | 2 | 15 |
| `caffe-cifar-10` | medium | machine-learning | 1 | 2 | 20 |
| `cancel-async-tasks` | hard | software-engineering | 1 | 2 | 15 |
| `chess-best-move` | medium | games | 1 | 2 | 15 |
| `cobol-modernization` | easy | software-engineering | 1 | 2 | 15 |
| `code-from-image` | medium | software-engineering | 1 | 2 | 20 |
| `configure-git-webserver` | hard | system-administration | 1 | 2 | 15 |
| `constraints-scheduling` | medium | personal-assistant | 1 | 2 | 20 |
| `count-dataset-tokens` | medium | model-training | 1 | 2 | 15 |
| `crack-7z-hash` | medium | security | 1 | 4 | 30 |
| `custom-memory-heap-crash` | medium | debugging | 1 | 2 | 30 |
| `db-wal-recovery` | medium | file-operations | 1 | 2 | 15 |
| `dna-assembly` | hard | scientific-computing | 1 | 2 | 30 |
| `dna-insert` | medium | scientific-computing | 1 | 4 | 30 |
| `extract-elf` | medium | file-operations | 1 | 2 | 15 |
| `extract-moves-from-video` | hard | file-operations | 1 | 2 | 30 |
| `feal-differential-cryptanalysis` | hard | mathematics | 1 | 2 | 30 |
| `feal-linear-cryptanalysis` | hard | mathematics | 1 | 2 | 30 |
| `filter-js-from-html` | medium | security | 1 | 4 | 30 |
| `financial-document-processor` | medium | data-processing | 1 | 4 | 20 |
| `fix-code-vulnerability` | hard | security | 1 | 2 | 15 |
| `fix-git` | easy | software-engineering | 1 | 2 | 15 |
| `gcode-to-text` | medium | file-operations | 1 | 2 | 15 |
| `git-leak-recovery` | medium | software-engineering | 1 | 2 | 15 |
| `git-multibranch` | medium | system-administration | 1 | 2 | 15 |
| `headless-terminal` | medium | software-engineering | 1 | 2 | 15 |
| `kv-store-grpc` | medium | software-engineering | 1 | 2 | 15 |
| `large-scale-text-editing` | medium | file-operations | 1 | 2 | 20 |
| `largest-eigenval` | medium | mathematics | 1 | 2 | 15 |
| `llm-inference-batching-scheduler` | hard | machine-learning | 1 | 2 | 30 |
| `log-summary-date-ranges` | medium | data-processing | 1 | 2 | 15 |
| `mailman` | medium | system-administration | 1 | 2 | 30 |
| `make-doom-for-mips` | hard | software-engineering | 1 | 2 | 15 |
| `make-mips-interpreter` | hard | software-engineering | 1 | 2 | 30 |
| `merge-diff-arc-agi-task` | medium | debugging | 1 | 4 | 15 |
| `model-extraction-relu-logits` | hard | mathematics | 1 | 2 | 15 |
| `modernize-scientific-stack` | medium | scientific-computing | 1 | 2 | 10 |
| `multi-source-data-merger` | medium | data-processing | 1 | 2 | 15 |
| `nginx-request-logging` | medium | system-administration | 1 | 2 | 15 |
| `openssl-selfsigned-cert` | medium | security | 1 | 2 | 15 |
| `overfull-hbox` | easy | debugging | 2 | 4 | 12 |
| `password-recovery` | hard | security | 1 | 2 | 15 |
| `path-tracing-reverse` | hard | software-engineering | 1 | 2 | 30 |
| `path-tracing` | hard | software-engineering | 1 | 2 | 30 |
| `polyglot-c-py` | medium | software-engineering | 1 | 2 | 15 |
| `polyglot-rust-c` | hard | software-engineering | 1 | 2 | 15 |
| `protein-assembly` | hard | scientific-computing | 1 | 4 | 30 |
| `prove-plus-comm` | easy | software-engineering | 1 | 2 | 15 |
| `pypi-server` | medium | software-engineering | 1 | 2 | 15 |
| `pytorch-model-cli` | medium | model-training | 1 | 2 | 15 |
| `qemu-alpine-ssh` | medium | system-administration | 1 | 4 | 15 |
| `qemu-startup` | medium | system-administration | 1 | 4 | 15 |
| `query-optimize` | medium | data-science | 1 | 2 | 15 |
| `raman-fitting` | medium | scientific-computing | 1 | 2 | 15 |
| `regex-log` | medium | data-processing | 1 | 2 | 15 |
| `sanitize-git-repo` | medium | security | 1 | 2 | 15 |
| `sparql-university` | hard | data-querying | 1 | 2 | 15 |
| `sqlite-db-truncate` | medium | debugging | 1 | 2 | 15 |
| `sqlite-with-gcov` | medium | system-administration | 1 | 2 | 15 |
| `torch-pipeline-parallelism` | hard | software-engineering | 1 | 4 | 15 |
| `torch-tensor-parallelism` | hard | software-engineering | 1 | 4 | 15 |
| `tune-mjcf` | medium | scientific-computing | 1 | 2 | 15 |
| `vulnerable-secret` | medium | security | 1 | 2 | 15 |
| `write-compressor` | hard | software-engineering | 1 | 2 | 15 |

## 第 1 步用的题：`fix-git`

- **任务**：用户切回 master 后找不到刚做的改动，要把这些改动找回来并合并进 master。改动在 detached HEAD 状态下的提交里，可以用 reflog 找到。
- **环境**：镜像 `alexgshaw/fix-git:20251031`，压缩后 158MB；1 核 2GB；agent 超时 15 分钟；工作目录 `/app/personal-site`。
- **判分**：比对两个文件的 md5，要求 `_includes/about.md` 和 `_layouts/default.html` 与 `/app/resources/patch_files/` 下的参考文件一致。
- **选它的原因**：需要多步 git 操作，能把 loop 真正跑起来；判分确定；镜像小，本机也能跑。

## 判分校准（2026-12-02）

在云主机（阿里云香港，8 核 16GB，x86_64）上，我们的 harness 和 Harbor 各跑一遍子集 67 道的参考解，都是 4 并发。逐题比较 reward：

- **66 道两边一致**：60 道都是 1，6 道都是 0。
- **1 道不一致是我们的 bug**：`caffe-cifar-10` 的参考解单核训练 20 分钟跑不完。Harbor 记 `AgentTimeoutError` 后照常判分，得 0；我们的 oracle 模式把超时当成基础设施故障，没判分。已修（commit `2e4647c`），改成记 `agent_timeout` 后照常判分。修复后在云主机上重跑这一题：`agent_timeout`，reward 0，和 Harbor 一致。至此 67 道逐题一致。

两边都是 0 的 6 道，参考解本身已经拿不到分。原因都在题目镜像或参考解内部，与 harness 无关：

| 题目 | 原因 |
|---|---|
| `qemu-startup`、`qemu-alpine-ssh` | 镜像里 Debian 11 的 apt 索引过期，判分脚本 `apt-get install curl` 返回 404，判分没开始 |
| `make-doom-for-mips` | 同样的 apt 404，参考解装不上 clang，编译失败 |
| `build-pmars` | 参考解锁定的 `dpkg-dev 1.22.21` 在 Debian trixie 源上已经没有了 |
| `protein-assembly` | 参考解里 dnachisel 求解器失败（`NoSolutionError`），两边各跑一次都失败 |
| `build-cython-ext` | 题目自己的 10 项检查全过，pyknotid 0.5.3 仓库自带的 18 个测试里有 1 个失败，多半是依赖版本漂移 |

对 agent 评测的影响：这 6 道（加上 `caffe-cifar-10`，参考解在题目给的资源下都做不完）agent 也很难拿分，但仍留在子集里，因为不同 agent 版本面对的是同一批题，对比依然公平。报成功率时注明“参考解上限 60/67”。

## 待核实

DeepSeek-V4.1-Flash 技术报告（arXiv 2609.19969）的 Table 4 显示，pi 在 “Terminal-Bench 2.1” 上得 86.1。官方 hub 上找不到 2.1 这个版本，它和 2.0 的关系未知。这个数字是 DeepSeek 自己报的，引用前要先核实。
