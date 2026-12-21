# RA-LSBO R9 · Case A 与 Case B 外部对比

基础代码为 [服务器 R9 固定提交](https://github.com/Luyi1235/RA-LSBO/tree/60d3d4ef8a609570c86dbb45b77642a6c0e1e701)，历史数据为[最终结果固定提交](https://github.com/Luyi1235/RA-LSBO/tree/27625f66eef2515ffb940103f5631e2fe28f33f1/results/r9-final)。本入口只做外部实验。保留原来的工作机和服务器入口，单独生成新结果，不自动提交或上传。

## 运行

在有服务器配置的机器上，从本开发分支的独立、干净检出目录运行。工作机可以负责调度。不要在只有 32 个逻辑处理器的工作机上直接开 90 路。推荐分配 96 个逻辑处理器并为优化服务和短时物理子进程预留足够内存。90 是两算例共用的并发上限，不设置 CPU 亲和性。数值库限单线程。各轨迹内按顺序逐点评价。

沿用上次的 Rcaide_vsp、RCAIDE_LEADS 1.2.1 和 Formal320 physical-base。外部优化器用独立的 Python 3.11 环境，版本清单在 [requirements-x57-external.txt](../../requirements-x57-external.txt)。检查该环境是否已安装 SBArchOpt 及 arch-sbo 依赖。勿在物理环境内覆盖安装。如实际路径不同，传入脚本参数。以下为 PowerShell 示例。

```powershell
$entry = '.\experiments\x57_arch\Start-External20.ps1'
$paths = @{
    Python = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
    ExternalPython = 'D:\RA-LSBO\x57-baseline-py311\Scripts\python.exe'
    Physical = 'D:\RA-LSBO\x57-qualification-v1-final\physical-base'
    Runs = 'D:\RA-LSBO\runs'
}
# 可选，独立检查环境、归档、合成反馈。零物理调用。
& $entry @paths
# 正式运行。该命令本身也先完成全部预检。
& $entry @paths -Run
```

脚本在 Git 本地缺少固定结果提交时从 origin 获取该提交。只提取三份历史计划及相应 N64 原始台账，按固定 SHA-256 校验。结果提交对象也可预先在本地获取。直接用 Python 时，先确保固定结果提交已在本地或用 `--reference` 指向保留原始字节的 `results/r9-final` 子树。

```powershell
$py = $paths.Python
$cli = '.\experiments\x57_arch\external20.py'
& $py -B -u $cli
& $py -B -u $cli --run --workers 90 --until 64 --physical $paths.Physical --external-python $paths.ExternalPython --runs $paths.Runs
```

上面两种启动方式选一种。Python 不带模式参数仅打印计划。可用 `-Until 16` 或 `--until 16` 令两批任务都在 N16 后停下。继续时保持代码、路径、解释器和并发数不变，重新运行原入口，设置终点为 64。预检或续跑失败时核对日志，勿删除已有任务目录。仅从完整台账再生成报告时将 Python 命令中的 `--run` 改为 `--summarize`。

## 冻结的实验设计

| 项目 | 约定 |
|---|---|
| 方法 | RA-LSBO R9、在线 logCEI、适配版 SCBO、Mixed GA、Random Search、ArchSBO-GP（统一预筛适配） |
| Case A | 固定载荷 41 kg，最小化任务储能消耗 Wh |
| Case B | 最大化原 R9 运输效用，同时保留原始能效 kg/kWh |
| 物理与预算 | 沿用 R9 设计空间、物理约束、47,000 Wh 端侧调度上限、N8 共享初始化、N64 总预算 |
| 原 6 个种子 | 104729、130363、155921、196613、230003、262147。仅新增 ArchSBO 的 N9–64 |
| 新 14 个种子 | 300007、310019、320009、330017、340007、350003、360007、370003、380041、390001、400009、410009、420001、430007。按列出的顺序继续原有的布局轮转 |
| 预先指定的主要终点 | N64 最佳可行值。N16、N32、N48 展示过程。每个算例按相同种子配对，保留全部运行和无可行解计数 |

原 6 个种子曾用于开发诊断。全部 20 个种子用于综合报告，独立验证单列新 14 个。原六种子和新十四种子的配对结果分别保留。A1、A2、A3 均不调度、不进入统计。原 Case A 的台账还包含消融记录，读入时仅提取共享点、完整算法和四个外部对照。Case B 的共享点和完整算法来自旧 A1 工作机归档，其他四种方法来自服务器归档。既有 N9–64 记录仅用于报告。

每批每个算例含 3 个原种子补跑和 7 × 6 条新种子轨迹。两个算例合计 90 条轨迹。每批有 112 次共享初始化和 5,040 次自主评价。每批依次运行四个检查点后释放优化器，再进入下一批。90 是并发上限，检查点同步和不同优化器的选点成本会影响实际利用率。

| 检查点 | 第一批累计新增 | 两批合计新增 |
|---|---:|---:|
| N16 | 832 | 1,664 |
| N32 | 2,272 | 4,544 |
| N48 | 3,712 | 7,424 |
| N64 | 5,152 | 10,304 |

不重做已经完成的资格实验。合成预检不计物理调用。早停、物理拒绝和数值失败仍占用对应预算。已启动但回执不明的任务沿用原有隔离机制，无自动重投。

## ArchSBO 的公平性和适配边界

实现见 [archsbo20.py](archsbo20.py)。论文中建议写 **ArchSBO-GP (screened adaptation)**，内部标识 `archsbo_gp_screened`。它是 SBArchOpt 官方求解器的 R9 接口适配。公开工厂 `get_arch_sbo_gp` 使用 SBArchOpt 1.7.1、SMT 2.14.1、pymoo 0.6.1.5。沿用原生采集、约束聚合、隐约束、内部种群规模、迭代停止及单点选取策略。下列设置在两个算例和全部种子间一致。

1. 以相同 8 个共享观测直接初始化，核对解码后的设计和身份。原生 KPLS 默认 10 个分量需要至少 11 个训练点，故固定 `kpls_n_dim=None` 使用完整 Kriging。未搜索分量数、核参数或可行概率阈值。完全没有可训练点时由原生逻辑继续抽样，每次实际评价均计费。
2. 名义变量使用 Choice，有序变量按原始顺序编码，连续变量沿用物理边界。通过同一条件激活规则、构型规范化、几何及电机预筛。静态判定只使用各方法共有的廉价信息。内部进化搜索拒绝不合法的试探点，按公共设计空间随机重抽至合法，不向某个布局或边界移动。静态重抽设限 512 次。
3. 原生最终提案若违规或重复，先从当次已打分的末代候选中筛出可送算的点，用原生选择规则选一个，不重新局部精修。若没有可用点则重新 ask。每个评价位置最多 100 次 ask，超出隔离。拒绝点没有物理调用、目标或 tell。所有已送算点只允许一次按序反馈。公开记录每个位置的 ask 数、拒绝提案数、是否回到末代候选和代理训练状态。
4. 仅传递该轨迹按时取得的设计、完成状态、真实目标与已知精确约束。Case A 的优化损失为 Wh，Case B 为负运输效用。截断目标和缺失或区间约束在原生接口中用 NaN 表示。不额外输入能量下界、任务阶段记录、其他算法历史、RA-LSBO 模型、构型先验、排名或最终解。没有给 ArchSBO 增设奖励、改进采集函数或增加物理预算。
5. 统一的是物理评价预算和静态可送算条件。各方法内部计算量、静态候选生成方式不同。ArchSBO 选点可能明显慢于其他基线，不能用物理调用次数推断墙钟时间加速比。

## 产物与检查

输出根目录为 `<Runs>/x57-r9-external20-<代码提交前10位>`。第一批 10 个种子的快照在各算例的 `wave1-nN`，全部 20 个种子的快照在 `caseA/all20-nN` 和 `caseB/all20-nN`。N64 完成时检查根目录 `wave2-n64.json` 中的 `complete20`、`new_calls=10304`、`peak<=90`。若有隔离事件，核查 `isolated.json` 和相关任务日志。需要命令成功退出并核对两组完整归档后才能作为最终结果。

- `external_checkpoints.csv`、`external_trajectories.csv` 含全部六个方法，`external_paired.csv`、`external_paired_new.csv`、`external_paired_old.csv` 分别给出对应种子集合的配对统计。Case B 的 `raw_*.csv` 另报无奖励原始能效。
- `archsbo_audit.csv` 的 refused 只计最终候选被拒绝的次数，不累计内部种群抽样。模型未训练时也保留该次记录。
- `calls.jsonl.gz` 仅含本轮新增的已收费观测。与固定历史提交合用即可追溯旧数据。各检查点均为累计快照，不能相加。仅新建归档，已有快照重算时逐文件核对，不覆盖冲突。
- 代码、环境和历史输入在物理调用前核对。单条轨迹的选点或回执异常会单独隔离。恢复时重新建立优化器并核对已有选点，复用已核验回执，拒绝无凭据重跑。合成测试不能替代服务器环境预检。

在含两类优化依赖的测试环境中，可从仓库根目录运行 `python -B -m unittest experiments.x57_arch.test_external20 experiments.x57_arch.test_server_r9`，使用冻结模型和合成台账，不启动物理求解器。
