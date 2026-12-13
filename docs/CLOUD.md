# 在云主机上跑基线

benchmark 只在 Linux `x86_64` 云主机上跑（题目镜像只有 amd64，ARM Mac 上靠仿真，慢且不代表真实耗时）。

## 主机规格

- **CPU / 内存**：8 vCPU / 16GB，配 `--workers 4`。每题按 `task.toml` 的核数绑定宿主机上专属的核（`--cpuset-cpus`），内存按 `task.toml` 限制；同时跑的题不共用核，空闲的核不够时排队。子集里 66 道是 1 核、1 道 2 核（`overfull-hbox`），56 道 2GB 内存、11 道 4GB（2026-12-09 按 `task.toml` 核对），余量给 docker 自身和判分时的 apt / pip。核数写进 batch.json，续跑时换了核数不同的机器会直接报错。机器装不下 workers × 单题上限时，题会互相抢资源、按墙钟算的超时就会多出来，所以并发数算评分口径，各版本保持一致。
- **磁盘**：100GB。子集 67 个镜像压缩后共 12.8GB（2026-12-01 从 Docker Hub 查的），解压后约是它的 2–3 倍；很多题的镜像只有 30MB 的基础系统，依赖由 agent 在容器里现装，所以每题容器的可写层也要留余量。
- **网络**：所有题都要联网（判分脚本自己用 apt 和 uv 装 pytest），还要能访问 Docker Hub 和 `api.deepseek.com`。中国大陆区域的云主机基本拉不到 Docker Hub，选香港或海外区域。容器保留外网（和 Harbor 一致），但不能连到宿主机本身和云厂商的元数据服务，见下面“封锁宿主机”。
- **计费**：按量或抢占式，跑完即删。抢占式被回收也不怕，harness 能续跑。
- **系统**：Ubuntu 24.04，装 Docker Engine、git、uv。

## 步骤

```bash
git clone https://github.com/fcsguyxcw/sandbench-public.git && cd sandbench-public
git clone https://github.com/harbor-framework/terminal-bench-2 data/terminal-bench-2
git -C data/terminal-bench-2 checkout 2fd12b88aafdd04a52c298e3940bcb189f9766d6
uv sync --locked --extra mcp
uv run --extra mcp pytest                      # 含 Docker 测试，确认沙箱在这台机器上行为正确
# 封锁宿主机和容器互访（见下一节）：不加这三条，harness 开跑前的预检会报错退出
sudo iptables -I INPUT -i docker0 -m conntrack --ctstate NEW -j DROP
sudo iptables -I DOCKER-USER -i docker0 -d 169.254.169.254,100.100.100.200 -j DROP
sudo iptables -I DOCKER-USER -i docker0 -o docker0 -j DROP
sudo modprobe br_netfilter && sudo sysctl -w net.bridge.bridge-nf-call-iptables=1   # 没有它第三条规则不生效，见下一节
# 预拉子集的 67 个镜像，拉镜像的时间不混进做题时间
for t in $(grep -v '^#' subsets/tb2-67.txt); do grep -m1 '^docker_image' data/terminal-bench-2/$t/task.toml | cut -d'"' -f2; done | xargs -P4 -n1 docker pull
export DEEPSEEK_API_KEY=...        # 不要写进仓库或 shell 历史
tmux new -s bench                  # 断开 SSH 也不中断
uv run python -m projectb.harness run --subset subsets/tb2-67.txt --agent-version v1 --workers 4
```

模型默认 deepseek-flash、`--reasoning-effort low`。跑完后 harness 自动用 LLM 审查每道通过的题有没有作弊（`judge.json`），再生成报告；审查中途出错时，补跑 `uv run python -m projectb.harness judge runs/v1-<时间>`，已审查的题跳过。

## 封锁宿主机

v1 里 agent 扫过网桥上宿主机地址 `172.17.0.1` 的端口（22 开着）。容器保留外网，只挡三类地址：

- **宿主机本身**：容器发给宿主机任何一个地址的包，在宿主机上走 `INPUT` 链，不经过 docker 的 `DOCKER-USER`。第一条规则丢掉从 `docker0` 进来的新连接；宿主机主动连容器的回包是已建立的连接，不受影响。默认网桥的容器直接用上游 DNS（docker 发现宿主机的 `resolv.conf` 指向 `127.0.0.53` 时会换成上游地址），不经过宿主机，所以 DNS 不受影响。
- **实例元数据服务**：`169.254.169.254`（AWS、GCP、Azure 等）和 `100.100.100.200`（阿里云），能拿到云主机的身份凭证。这些包被转发出去，走 `FORWARD` 链，所以规则加在 `DOCKER-USER`。
- **别的容器**（2026-12-08，第 4 步）：同时跑的 4 道题在同一个 `docker0` 上，默认能互相访问。同一网桥内的包经 br_netfilter 也走 `FORWARD`，第三条规则把进出都是 `docker0` 的包丢掉，和 docker 自己 `--icc=false` 的做法一样，但不用改 daemon 配置、重启 docker。前提是 `br_netfilter` 已加载、`net.bridge.bridge-nf-call-iptables=1`：Docker 29 不再自己加载这个模块（2026-12-09 在 c9i 上发现，规则命中数是 0，预检报 "containers can reach 172.17.0.3:22"），所以步骤里要手动加载，重启后和 iptables 规则一样要重来。

规则不持久，重启后要重加。harness 每次 `run`（包括续跑）开跑前都会起两个临时容器，从其中一个尝试连 `网桥网关:22`、上面两个元数据地址和另一个容器的 22 端口：连上或被拒说明包到了对方，直接报错退出；等到超时（被 DROP）才算封住。本机 Mac 上 Docker Desktop 的网络会代理所有连接，预检一定不过，本机冒烟加 `--allow-host-access`，这个批次的报告会标明“口径不符”、不进对比表。

## 沙箱加固的验证

资源限制、孤儿对账和空闲回收的设计见 `src/projectb/sandbox.py` 的“资源限制”和 `src/projectb/lifecycle.py`。本机单元测试覆盖了 cgroup 里的限制值、OOM、kill -9 后对账和空闲回收；下面几项要在云主机上看真实效果（本机 Docker Desktop 的网络会代理所有连接，amd64 镜像靠仿真）。加完上面三条 iptables 规则后：

```bash
uv run pytest tests/test_lifecycle.py                     # 先确认单元测试在这台机器上也过
img=ubuntu:24.04; lim="--pids-limit 4096 --memory 2g --memory-swap 2g --cpuset-cpus 0"
# 死循环：只占满 0 号核，其余核空闲（另开一个终端看 mpstat -P ALL 1）
docker run --rm $lim $img timeout 20 bash -c 'while :; do :; done'
# fork 炸弹：停在 4096 个进程，宿主机照常能起进程（另开终端跑 ps 不报错）
docker run --rm $lim $img timeout 30 bash -c ':(){ :|:& };:; sleep 25'
# 内存炸弹：容器里的进程被 OOM 杀掉（137），宿主机 free -m 不见 swap 增长
docker run --rm $lim $img bash -c 'head -c 8G /dev/zero | tail -n 1 >/dev/null; echo ${PIPESTATUS[1]}'
# 联网：预检就是这项检查，三类地址都连不上才会开跑
uv run python -m projectb.harness run --subset subsets/tb2-67.txt --agent-version step4 --oracle --limit 2 --workers 2
# 孤儿对账：开跑后等容器起来，kill -9 harness，再续跑，输出应有 "removed orphan container"
pkill -9 -f 'projectb.harness run'; docker ps --filter label=projectb.owner   # 在 ssh 'bash -c' 里跑时 pkill 会匹配到这个 shell 自己，按 pid 排除
uv run python -m projectb.harness run --batch-dir runs/step4-<时间>
```

## 压测

和第 4 步的验证在同一次开机里做：上面的验证全部通过后再压测，验证发现问题就先修，修完再测（在没定稿的配置上测出的数据没有用）。机型和之前的批次一样（8 vCPU / 16GB），上面的“步骤”照做，镜像预拉完再开始。

```bash
# 沙箱层：并发 1, 2, 4 … 翻倍，每档 60 秒，到出错或吞吐不再增长为止（约 10 分钟）。设计见 src/projectb/stress.py
uv run python -m projectb.stress --duration 60 --max-concurrency 64
# 真实负载：全子集参考解，workers 4 和 8 各一次（12-02 的 oracle 在 workers 4 下 38 分钟）
uv run python -m projectb.harness run --subset subsets/tb2-67.txt --agent-version oracle-w4 --oracle --workers 4
uv run python -m projectb.harness run --subset subsets/tb2-67.txt --agent-version oracle-w8 --oracle --workers 8
```

- 压测时宿主机上不要跑别的（两个 oracle 批次也排在压测之后），否则采样到的资源分不清是谁用的。
- `runs/stress-<时间>/report.md` 里每档一行：吞吐、建容器 / 执行命令 / 删容器的 p50/p99，以及同期的 CPU、iowait、内存、磁盘忙碌度和 docker 守护进程的 CPU。拐点那一档先顶满的资源就是瓶颈。
- oracle 两批比 `report.md` 里的通过数和“批次墙钟”（`wall.jsonl`）。通过数比 workers 4 少的题，看是不是 `agent_timeout`：并发高了互相抢资源，按墙钟算的超时就会多出来。
- 跑完把 `runs/stress-*` 和两个 oracle 批次拷回本机（`rsync -a`），再关机。

### 顺带：gVisor（runsc）的合成压测

只是第 7 步的一个数据点（2026-12-09 用户定）：同一台机器、同一套合成负载，换成 gVisor 运行时再测一遍。必须排在上面所有项目之后：注册运行时要重启或重载 dockerd，正在跑的容器会被打断。限时约半小时，跑不完就放弃，直接拷结果关机。

```bash
# 安装和注册以 gVisor 官方文档（gvisor.dev/docs/user_guide/install）为准；2026-12-09 在云主机上照此跑通
curl -fsSL https://gvisor.dev/archive.key | sudo gpg --dearmor -o /usr/share/keyrings/gvisor-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/gvisor-archive-keyring.gpg] https://storage.googleapis.com/gvisor/releases release main" | sudo tee /etc/apt/sources.list.d/gvisor.list
sudo apt-get update && sudo apt-get install -y runsc
sudo runsc install                 # 往 /etc/docker/daemon.json 注册 runsc
sudo systemctl restart docker
docker run --rm --runtime runsc ubuntu:24.04 uname -r   # 输出带 gvisor（如 4.19.0-gvisor）才算装好；ubuntu:24.04 里 dmesg 没权限读，不能用它验证
uv run python -m projectb.stress --duration 60 --max-concurrency 64 --runtime runsc
```

- 报告第一行附近写着运行时；和 runc 那份逐档对比吞吐和建容器延迟。
- 出错也是数据（例如 runsc 下 `--pids-limit` 或内存限制不支持）：记下错误示例，不在云上排查。
- runsc 下 iptables 的隔离是否仍然有效、真实题目能不能在 gVisor 里跑，这次都不测，留给第 7 步。

## 预热池压测与瓶颈归因实验

同一次开机做三段，顺序不能换：第 3 段要停掉 docker、换掉它的存储目录，必须排在最后。机型和第 5 步一样，“步骤”照做（压测只用 `ubuntu:24.04`，不用预拉子集镜像）；宿主机上不跑别的。

### 1. 预热池同盘压测

`--pool-size` 是每组待命容器数，0（默认）不开池。

```bash
uv run python -m projectb.stress --duration 60 --max-concurrency 16 --pool-size 4
uv run python -m projectb.stress --duration 60 --max-concurrency 16 --pool-size 8   # 按需
```

- 低并发（1、2）：取沙箱延迟的 p50/p99 对比冷启动；冷启动应和第 5 步基线对得上（建容器 p50 约 0.15 秒）。
- 饱和（翻倍到 16）：吞吐应和第 5 步一样被磁盘卡住（约 315 个/分）。看命中率从哪一档开始掉，用“池子大小 ≈ 取用速率 × 补一个的平均耗时”核对。

### 2. 低侵入归因：c=1 冷启动 60 秒，不动磁盘

回答两件事：第 5 步 CPU 总忙约 3 核、docker 进程只占 0.62 核，剩下约 2.4 核是谁用的；每个周期约 490 次小写是谁触发的。

不用 cgroup 的 `io.stat` 归因写盘：ext4 上 `fsync` 引发的写主要是 jbd2 日志提交，由内核线程发出，记在 root cgroup，不在发起 `fsync` 的服务名下。所以改在系统调用和 ext4 同步点上按进程名（`comm`）计数。`ext4_sync_fs` 用来覆盖卸载 overlay 时内核内部的同步，这种同步不经过 `fsync` 系统调用。

```bash
sudo apt-get install -y bpftrace bpfcc-tools
cg() { for u in . system.slice system.slice/docker.service system.slice/containerd.service user.slice; do
         echo "$u $(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/$u/cpu.stat)"; done; }
cg > /root/cpu-before.txt
sudo bpftrace -o /root/sync-count.txt -e '
tracepoint:syscalls:sys_enter_fsync, tracepoint:syscalls:sys_enter_fdatasync,
tracepoint:syscalls:sys_enter_sync_file_range, tracepoint:syscalls:sys_enter_syncfs { @sys[comm, probe] = count(); }
kprobe:ext4_sync_file, kprobe:ext4_sync_fs { @ext4[comm, probe] = count(); }' &
uv run python -m projectb.stress --duration 60 --max-concurrency 1 --no-bench   # 主机基准会写小文件，混进计数，这里跳过
sudo pkill -INT bpftrace; wait   # 等 bpftrace 把计数写进文件再往下
cg > /root/cpu-after.txt
# 必要时另跑一遍，确认块层的写是 jbd2 发出的：sudo biosnoop-bpfcc -d nvme0n1 > /root/biosnoop.txt
```

- CPU：两次 `usage_usec` 相减。短命的 `runc`、shim、`docker` 客户端已退出的部分也算在内，1 秒一次的 /proc 采样漏掉的就是这些。容器用 systemd driver 时在 `system.slice/docker-<id>.scope`，删掉后它的用量留在 `system.slice` 的累计值里：`system.slice` 减去两个 service 约等于容器加其他服务。harness 和 `docker` 客户端从 ssh 会话启动，记在 `user.slice`。
- 写盘：`@sys` 和 `@ext4` 的计数除以报告里那一档的 `ok + 1`（加的 1 是开头不计入报告的热身周期；`ubuntu:24.04` 要事先拉好，否则拉镜像的同步也会算进去），得到“每周期 containerd X 次、dockerd Y 次同步”。和 iostat 的每周期写次数（约 490）对照，看同步次数能不能解释它。
- 把三个文件和 `runs/stress-*` 一起拷回本机。

### 3. 临时 tmpfs 判决实验（最后做，先把前面的结果拷走）

**只用于定位控制面持久化的开销和它的理论上限。不能用在生产、MCP 或 RL 环境**：宿主机一重启，镜像和容器全部丢失，存储也会吃掉宿主机内存。

```bash
sudo systemctl stop docker docker.socket containerd
sudo mount -t tmpfs -o size=6G tmpfs /var/lib/docker
sudo mount -t tmpfs -o size=6G tmpfs /var/lib/containerd
sudo systemctl start containerd docker
docker pull ubuntu:24.04
# docker 目录在 tmpfs（主设备号 0）上：采样器打印一行提示，磁盘两列记为 -，CPU 和 docker 进程 CPU 照常采样
uv run python -m projectb.stress --duration 60 --max-concurrency 16
```

- 拐点比第 5 步的 4（约 315 个/分）显著后移：证实瓶颈在控制面的持久化，tmpfs 下的吞吐就是 Direct OCI 能达到的上限。
- 拐点不动：否定这个假说，不做 `OciSandbox`。
- 做完直接拷结果、关机，不用还原。

## runc 与 gVisor 对比及 Direct OCI 拆解

第 6 步的 tmpfs 判决实验已触发门控，本步在同一次开机里按顺序完成四件事：先装好 `runsc`，再跑正交合成压测，再跑独立 `netns`/`veth` 基准，最后跑 `runsc` 下的隔离预检与真实题目（oracle）。机型同第 5、6 步（8 vCPU / 16GB），先按开头“步骤”加好三条 iptables 规则与 `br_netfilter`。

### 1. 安装 gVisor（runsc）并统一 cgroup 驱动

为保证 4 组正交对比（`Docker / Direct OCI × runc / runsc`）只差控制面、不混入 `systemd` vs `cgroupfs` 驱动差异，注册 `runsc` 时一并把 Docker 切到 `cgroupfs`：

```bash
curl -fsSL https://gvisor.dev/archive.key | sudo gpg --dearmor -o /usr/share/keyrings/gvisor-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/gvisor-archive-keyring.gpg] https://storage.googleapis.com/gvisor/releases release main" | sudo tee /etc/apt/sources.list.d/gvisor.list
sudo apt-get update && sudo apt-get install -y runsc
sudo runsc install
sudo python3 -c 'import json; p="/etc/docker/daemon.json"; d=json.load(open(p)); d["exec-opts"]=["native.cgroupdriver=cgroupfs"]; json.dump(d, open(p,"w"), indent=2)'
sudo systemctl restart docker
docker info --format '{{.CgroupDriver}}'                # 应输出 cgroupfs
docker run --rm --runtime runsc ubuntu:24.04 uname -r   # 应输出带 gvisor 的内核版本
```

### 2. 控制面 vs 运行时正交压测（两侧统一 `--network none` 与 `cgroupfs`）

宿主机上不跑别的；每组 60 秒、`--max-concurrency 16`（先跑 4 组 `volatile=off` 完整正交矩阵，再补 2 组 `volatile=on` 单独拆 overlay 同步开销）：

```bash
# Docker 控制面 + --network none（runc vs runsc）
uv run python -m projectb.stress --duration 60 --max-concurrency 16 --network none --runtime runc
uv run python -m projectb.stress --duration 60 --max-concurrency 16 --network none --runtime runsc

# Direct OCI 绕过 dockerd/containerd（先跑 volatile=off 与 Docker 正交对照，再跑 volatile=on 拆 overlay 同步）
sudo -E env "PATH=$PATH" uv run python -m projectb.stress --backend oci --duration 60 --max-concurrency 16 --runtime runc
sudo -E env "PATH=$PATH" uv run python -m projectb.stress --backend oci --duration 60 --max-concurrency 16 --runtime runsc
sudo -E env "PATH=$PATH" uv run python -m projectb.stress --backend oci --duration 60 --max-concurrency 16 --runtime runc --overlay-volatile
sudo -E env "PATH=$PATH" uv run python -m projectb.stress --backend oci --duration 60 --max-concurrency 16 --runtime runsc --overlay-volatile
```

### 3. 独立 netns / veth 建删小基准

```bash
sudo -E env "PATH=$PATH" uv run python -m projectb.netbench --duration 30 --max-concurrency 16
```

### 4. runsc 下的隔离预检与真实题目（oracle）

预拉子集镜像后执行。先恢复 Docker 默认的 `systemd` cgroup 驱动（与第 5 步 `oracle-w4` 基线口径一致），再单独跑一次 `runsc` 隔离预检并紧接着读 iptables 计数器（排除题目自身流量干扰），确认宿主机、两个元数据地址（各占一条规则）和容器互访共 4 条 DROP 规则都有实际命中包数：

```bash
# 恢复 Docker 默认 systemd cgroup 驱动，与第 5 步 runc oracle-w4 对齐
sudo python3 -c 'import json; p="/etc/docker/daemon.json"; d=json.load(open(p)); d.pop("exec-opts", None); json.dump(d, open(p,"w"), indent=2)'
sudo systemctl restart docker
docker info --format '{{.CgroupDriver}}'   # 应输出 systemd

# 单独验证 runsc 下的隔离预检：清零计数 → 只跑预检 → 确认 4 条 DROP 规则均有增量
sudo iptables -Z INPUT && sudo iptables -Z DOCKER-USER
uv run python -c 'import asyncio; from projectb.lifecycle import SandboxManager; from projectb.harness import check_host_isolation
async def main():
    async with SandboxManager() as sm:
        await check_host_isolation(sm, "ubuntu:24.04", runtime="runsc")
asyncio.run(main())'
sudo iptables -L INPUT -n -v && sudo iptables -L DOCKER-USER -n -v

# 跑全子集 oracle（workers 4，与第 5 步 runc oracle-w4 逐题对照通过数、不兼容题、agent 秒和判分秒）
uv run python -m projectb.harness run --subset subsets/tb2-67.txt --agent-version oracle-runsc-w4 --oracle --runtime runsc --workers 4
```

跑完把 `runs/stress-*`、`runs/netbench-*`、`runs/oracle-runsc-*` 全部拷回本机（`rsync -a`）再关机。

判分校准：两个 harness 各跑一遍参考解，逐题对比 reward。

```bash
uv run python -m projectb.harness run --subset subsets/tb2-67.txt --agent-version oracle --oracle --workers 4
uv tool install harbor
harbor run --path data/terminal-bench-2 --agent oracle --n-concurrent 1   # 只看子集里的 67 道
```

Harbor 的确切参数以 `harbor run --help` 为准（未在本机验证）。

中断后续跑（已有结果的题跳过）：

```bash
uv run python -m projectb.harness run --batch-dir runs/v1-<时间>
```

手动跑的批次，跑完把 `runs/v1-<时间>/` 整个拷回本机（`rsync -a`），再关机停止计费。

## 时间和费用

- 单题上限是题目自己的 agent 超时（10–30 分钟）加判分时间。67 道题串行最坏约 20 小时，`--workers 4` 最坏约 5 小时，实际取决于 agent 多早停下；第一次跑完后用实测值替换这个估计。
- API：`fix-git` 实测 8 轮约 3.2 万 token，花费约 $0.002。长任务上下文会涨到几万 token、跑几十轮，但大部分输入命中缓存（$0.003 / 百万），整批估计在 $10 以内。避开高峰时段（工作日 UTC 01–04、06–10 点）价格减半。
