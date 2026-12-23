# R9 两案补充消融 · 84 路

一次提交 84 条轨迹。每条绑定一个独立物理核心上的一个 Linux 逻辑 CPU，优化器与物理子进程继承同一绑定。Case A、B 各 42 路。N8 共用，N9–N64 每条新增 56 次评价，每案 2352 次，合计 4704 次。能量上限 47000 Wh。沿用原 R9 物理判定、冷启动、评分和消融实现。

| 案例 | A1 | A2 | A3 |
| --- | --- | --- | --- |
| A | complete_observations_only | local_risk | no_risk_head |
| B | no_partial_energy | local_risk | no_risk_head |

Case A 的新 A1 仅以完整观测训练，所有调用计费去重。Case B 的旧 A1 屏蔽截断能量数值，保留截断事件。与原六种子正式结果一致。两案分开统计，不将两种 A1 合并。Case B 的新 A1 仍为单独补充。

种子为 300007、310019、320009、330017、340007、350003、360007、370003、380041、390001、400009、410009、420001、430007。

## 工作机下载和服务器部署

独立克隆本分支，核对固定提交，连同 .git 通过局域网传至新目录。保留原 ArchSBO 代码和任务。以下命令均在新仓库根目录运行。服务器无需联网。

- 保留原 R9_PYTHON 和 X57_R9_PHYSICAL 路径，使用原 R9 消融的物理 Python 和冻结资产。无需 ArchSBO 优化器环境。
- ABLATION14_ARCHIVE_REPO 指向含 f6f582362ca0001181a720e7e46dc86a7a7c3f71 的服务器本地 Git 仓库。复用原 ArchSBO checkout 即可。脚本校验五算法归档清单及各分片 SHA256，核对两案实验计划。选点进程只接收本种子的共享 N8 和本轨迹后续反馈。RA-LSBO N9–N64 仅用于报告。
- ABLATION14_AFFINITY 指向工作机生成并传到服务器的 CSV。建议列名 case,seed,arm,cpu，UTF-8 编码，每行一个对应关系。示例为 A,300007,A1,96，其中 96 仅表示列格式。使用真实排好的 CPU，不要照抄示例。arm 可写 A1/A2/A3 或上表精确方法名。cpu 是 Linux 逻辑 CPU 编号。若现有列名未识别，仅转换表头与标签，保持实际分配不变。
- ARCHSBO_AFFINITY 指向原 40 路 affinity.json。对照 Linux 拓扑检查插槽及核心，拒绝与这 40 核或其同核超线程重叠，也检查新任务之间的物理核心唯一性。
- 固定 ABLATION14_RUNS，所有重启均使用相同目录和提交。不要多开副本。脚本只写新实验目录，不自动上传。

以下示例使用默认路径，按服务器实际情况覆盖环境变量。

```bash
export ABLATION14_AFFINITY=/mnt/sda/work/R9-ablation14-server-affinity84.csv
export ABLATION14_ARCHIVE_REPO=/mnt/sda/work/ra-lsbo-archsbo-kpls40/checkout
export ARCHSBO_AFFINITY=/mnt/sda/work/ra-lsbo-archsbo-kpls40/runs/x57-r9-archsbo-kpls40-c02e4d3345/affinity.json
export ABLATION14_RUNS=/mnt/sda/work/ra-lsbo-ablation14/runs
nohup bash experiments/x57_arch/start_ablation14.sh --run --until 64 >>ablation14.log 2>&1 </dev/null &
echo "$!"
```

--run 已内置计划、归档、依赖和绑核校验。首次应看到 DISPATCH 84，随后出现两案各 42 个 TRAJECTORY 记录。没有分批启动或分阶段并发限制。建议监测 MemAvailable、内存压力、实际 CPU 绑定及最早的 N9 结算情况。启动 84 路并不意味着持续有 84 个 RCAIDE 求解进程，单条轨迹交替选点和求解。--plan 仅打印任务量，--check 只核验输入及环境，不调用求解器。

## 核验和断点恢复

目录为 ABLATION14_RUNS 下的 x57-r9-ablation14-w84/caseA 和 caseB。检查 progress.json、单轨迹日志、tasks 和出现异常时的 isolated.json。异常只隔离对应任务。重启原命令会跳过已完成轨迹，未完成轨迹按原顺序重放选点并核对已结算回执。已有 started.json 时原执行器不会再次发起该槽位的物理调用。不要删除证据、改种子或填入虚构目标值。isolated.json 属于异常发生时的记录，结合最近一次日志及验证通过的检查点判断。

各案齐备后自动输出 new14-n16、new14-n32、new14-n48、new14-n64。--summarize 可单独重建并复核。各目录的 calls.jsonl.gz 仅保存新增消融调用，配对表和轨迹表同时包含复用的 RA-LSBO。Case B 还输出未加效用修正的 raw 表。

## 合并原六种子

原六种子归档仅在 --merge 时需要，不影响启动。指定含 27625f66eef2515ffb940103f5631e2fe28f33f1 的 Git 仓库。可从原 External20 工作目录查找，或由工作机下载后连同 .git 传输。两个提交在同一个仓库时无需另外设置。

```bash
export ABLATION14_SIX_REPO=/path/to/repository-containing-original-six
bash experiments/x57_arch/start_ablation14.sh --merge --until 64
```

校验原消融计划与压缩回执文件摘要，并比对共享初始化与原 RA-LSBO。另存 all20-n16 至 all20-n64 的组合表。原六种子、新十四种子分别有 paired_old 和 paired_new。合并只用已有数据，仍仅将新调用写入压缩台账。
