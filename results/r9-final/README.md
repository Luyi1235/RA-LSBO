# RA-LSBO · R9 最终实验结果

## 正式解析算例 v0.4

[模型与任务依据](analytical-v04/MODEL04.md) · [消融与预分析](analytical-v04/README.md) · [汇总](analytical-v04/summary.csv) · [逐种子配对](analytical-v04/paired.csv) · [原始轨迹](analytical-v04/logs/) · [校验清单](analytical-v04/SHA256SUMS)

2026-12-25 冻结。20 个配对种子，N8 共享起点，N64 主终点。100 法定英里任务，起飞滑跑 ≤241 m，越过 50 ft 障碍的总距离 ≤448 m，可用能量 47 kWh。完整方法最优可行时间中位数 47.036 min，对 A1、A2、A3 分别为 19 胜 1 负、12 胜 8 负和 20 胜 0 负。A2 的配对符号检验 p = 0.503。Sobol 是消融参考，外部对比另行归档。v0.3 仅作同种子版本对照。

**[20 种子正式消融 · A1/A2/A3 与 RA-LSBO](ablation20/README.md)** 已归档。含原 6 个和新增 14 个种子，保留两组的独立统计与逐种子结果。

**[20 种子外部对比 · 五算法 N64](external20-five/README.md)** 已归档。两个算例共 200 条完整轨迹，含原 6 个开发种子和 14 个新增独立种子。ArchSBO 完成后另行补充，当前表格与排名仅涵盖五种算法。

**Case B 正式消融继续采用旧 A1。** 新 A1 的 N64 补充实验已单独归档，暂不纳入 Case B 正式消融的统计、排名和结论。Case A 的既有结果保持原样。

| 算例 | 实验与归档 | 主指标 | 状态 |
|---|---|---|---|
| Case A + B | [消融实验 · 20 种子](ablation20/README.md) | 能耗 ↓ 与运输效用 ↑ | **四组 N64 已归档** |
| Case A + B | [外部对比 · 20 种子](external20-five/README.md) | 能耗 ↓ 与运输效用 ↑ | **五算法 N64 已归档** |
| Case A | [外部对比 · 原 6 种子](case-a-external/README.md) | 任务储能消耗 Wh，越低越好 | **已完成 N64** |
| Case A | [消融实验 · 原 6 种子 · 新 A1](case-a-ablation/README.md) | 任务储能消耗 Wh，越低越好 | **已完成 N64** |
| Case B | [外部对比 · 原 6 种子](case-b-external/README.md) | 运输效用，越高越好 | **已完成 N64** |
| Case B | [正式消融 · 原 6 种子 · 旧 A1](case-b-ablation-old-a1/README.md) | 运输效用，越高越好 | **已完成 N64** |
| Case B | [补充实验 · 新 A1](case-b-ablation-new-a1/README.md) | 运输效用，越高越好 | **N64 已归档，仅作补充** |

## 正式消融 · 20 种子

各组在 N64 的最佳可行目标均值如下。胜平负按相同种子、相同预算从 RA-LSBO 一侧计算。Case A 采用新 A1，Case B 采用旧 A1。

| 方法 | Case A 任务储能 Wh ↓ | RA 胜/平/负 | Case B 运输效用 ↑ | RA 胜/平/负 |
|---|---:|---:|---:|---:|
| **RA-LSBO** | **42,620.39** | — | **1.81993** | — |
| A1 | 43,068.36 | 12/0/8 | 1.80728 | 12/1/7 |
| A2 | 43,561.63 | 19/0/1 | 1.77760 | 18/0/2 |
| A3 | 42,700.51 | 8/0/12 | 1.81128 | 12/0/8 |

[前 6 个与后 14 个种子分组统计](ablation20/README.md) · [逐种子配对](ablation20/paired.csv) · [各预算汇总](ablation20/summary.csv) · [原始归档](ablation20/archive/)

## 外部对比 · 20 种子

各方法在 N64 的最佳可行值按 20 个种子取均值。RA-LSBO 在 Case A 的 18 个种子和 Case B 的全部 20 个种子上排名第一。表中胜负以 RA-LSBO 为准，均无平局。

| 方法 | Case A 能耗 Wh ↓ | 胜 / 负 | Case B 运输效用 ↑ | 胜 / 负 |
|---|---:|---:|---:|---:|
| **RA-LSBO** | **42,620.39** | — | **1.81993** | — |
| 在线 logCEI | 44,657.63 | 20 / 0 | 1.71837 | 20 / 0 |
| SCBO 适配版 | 45,291.33 | 20 / 0 | 1.68578 | 20 / 0 |
| 混合变量 GA | 44,855.74 | 18 / 2 | 1.64896 | 20 / 0 |
| 随机搜索 | 45,570.28 | 20 / 0 | 1.64391 | 20 / 0 |

只计新增的 14 个独立种子，RA-LSBO 分别在 **12/14** 和 **14/14** 个种子上排名第一。将 RA-LSBO 的 N32 与同种子四个基线中最好的 N64 比较，全 20 种子中严格胜出的次数分别为 **15/20** 和 **20/20**。该比较衡量物理评价预算，包含 8 个共享初始点。

[分组统计与复核说明](external20-five/README.md) · [Case A 检查点](external20-five/archive/caseA/external_checkpoints.csv) · [Case B 检查点](external20-five/archive/caseB/external_checkpoints.csv) · [Case B 原始能效](external20-five/archive/caseB/raw_checkpoints.csv) · [完整归档](external20-five/archive/) · [SHA-256 清单](external20-five/archive/SHA256SUMS.txt)

## 论文图表与复现 · 原 6 种子

[论文图表方案与英文图注](paper/README.md) · [18 项文献与图表依据](paper/literature.md) · [主结果表 PDF](paper/preview/tables.pdf) · [LaTeX 源码](paper/preview/tables.tex) · [工作机复现](paper/reproduce.md) · [精简绘图包](paper/R9-plot-kit.zip)

**半预算下的外部对比。** 在 Case A 和 Case B 的全部六个配对种子上，RA-LSBO 用 32 次评价得到的最佳可行值均优于四个外部算法各自用 64 次评价的结果。以每个种子中最好的外部 N64 结果为参照，RA-LSBO 达到该水平的评价次数中位数分别为 **22 和 24**，最晚分别为第 26 和 31 次。计数含 8 个共享初始点。这是对现有轨迹的回顾性比较，衡量评价次数，未测量耗时加速比。

[![半预算逐种子比较和累计达到同种子最强外部终值的运行数](paper/preview/P2_efficiency.png)](paper/preview/P2_efficiency.pdf)

[主图 P1 外部对比与终值分布](paper/preview/P1_external.pdf) · [主图 P2 评价效率](paper/preview/P2_efficiency.pdf) · [主图 P3 正式消融](paper/preview/P3_ablation.pdf) · [逐种子达标数据](paper/preview/targets.csv) · [去奖励复核](paper/preview/B_raw32_vs_64.csv)

[可行率与能量早停率](paper/preview/F3_outcomes.png) · [最终可行设计](paper/preview/F4_geometry.png) · [全预算轨迹](paper/preview/S1_individual.png) · [Case B 重评分](paper/preview/S2_reward.png) · [新 A1 补充诊断](paper/preview/S3_caseB_supplement.png)

### A1 的两种定义

| 版本 | 代码标识 | 未完成评价如何使用 |
|---|---|---|
| **旧 A1，Case B 正式消融** | `no_partial_energy` | 屏蔽截断能量数值，仍使用已核验的截断事件 |
| **新 A1，Case A 消融与 Case B 补充实验** | `complete_observations_only` | 只计预算和去重，所有学习仅使用完整评价，包括完整但违反约束的设计 |

A2 将风险建模限制在构型分支内。A3 移除任务到达分类头。各消融组使用相同的 6 个种子，每个种子共享 8 次初始评价，之后各自顺序评价 56 次。调度上限为 47,000 Wh。

## 两组外部算法对比 · 原 6 种子

**在 N32、N48 和 N64 三个检查点，RA-LSBO 在两个算例的每个种子上均优于全部四个外部算法。** 按 N64 六个种子的均值，两个算例中最接近的外部方法都是在线 logCEI。与它相比，RA-LSBO 在 Case A 平均节省 1,643 Wh，在 Case B 的运输效用平均增加 0.08110。

| 方法 | Case A 能耗均值 Wh ↓ | RA-LSBO 节能幅度 | Case B 效用均值 ↑ | RA-LSBO 效用增幅 |
| --- | ---: | ---: | ---: | ---: |
| RA-LSBO | 42,458.6 | — | 1.82723 | — |
| 在线 logCEI | 44,101.4 | +3.72% | 1.74613 | +4.67% |
| 混合变量 GA | 45,291.8 | +6.22% | 1.73272 | +5.51% |
| SCBO 适配版 | 45,762.8 | +7.20% | 1.69044 | +8.12% |
| 随机搜索 | 45,875.0 | +7.44% | 1.65684 | +10.35% |

相对改善先按同一种子的对照值计算，再取六个种子的平均。每个算例使用六个配对种子，多个算法和检查点共用这些种子。Case B 用原始能效重新排序时，RA-LSBO 对四个外部方法也分别取得 6 胜 0 负。

![两组算例从 N20 至 N64 的平均最佳可行值与最终统计](R9-external-N64.png)

## Case A 消融 · 新 A1 · 原 6 种子

完整算法的六种子平均能耗最低，样本标准差也最小。对 A2 的优势最一致。对 A3 的平均优势依赖种子 130363，A3 在其余五个种子中赢了四次。[查看逐种子数据、预算变化和训练样本核验](case-a-ablation/README.md)。

| 方法 | 平均能耗 Wh ↓ | 样本标准差 | RA-LSBO 相对改善 | RA-LSBO 胜 / 负 | 自主可行数 / 336 | 能量早停数 / 336 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RA-LSBO | 42,458.6 | 208.3 | — | — | 270 | 2 |
| 新 A1 | 42,976.5 | 803.9 | +1.17% | 4 / 2 | 249 | 11 |
| A2 | 43,608.5 | 1,139.2 | +2.58% | 6 / 0 | 265 | 5 |
| A3 | 42,608.5 | 1,008.5 | +0.30% | 2 / 4 | 282 | 0 |

## 服务器数据核验 · 原 6 种子

[服务器原始归档](https://github.com/Luyi1235/RA-LSBO/tree/71d4cc4eb906c6ee7b09932531dc6a921fee7e5d) · [实验代码](https://github.com/Luyi1235/RA-LSBO/tree/60d3d4ef8a609570c86dbb45b77642a6c0e1e701) · [运行清单](publication.json)

- 共 4,092 次新评价，含通过资格检查的 12 次、Case A 联合实验 2,736 次、Case B 外部算法 1,344 次。峰值并发 72，物理评价跨度约 8 小时 19 分钟。
- 对照 SHA-256 清单核验评价台账，逐条核对正式评价的状态和目标值，再从可行记录重算 N16、N32、N48、N64 的最佳值及配对结果。各条搜索轨迹内未发现重复候选编号。
- Case A 的 SCBO 在种子 262147 第 34 次评价数值不收敛。该次计入预算，目标值为空，后续正常完成至 N64。
- Case B 完整算法的 384 个轨迹点与工作机记录逐项一致。服务器复用了参考数据，本轮无法据此独立验证两台机器对同一设计的求解误差。

## Case B 正式消融 · 旧 A1 · 原 6 种子

**RA-LSBO 的平均最佳可行运输效用为 1.82723，六个种子均进入前两名。** 对 A2 六战全胜，对 A3 五胜一负。与旧 A1 各胜三次，两者接近。以下统计仅限本轮四种方法。

| 方法 | 平均效用 ↑ | 样本标准差 ↓ | 中位数 ↑ | 最低值 ↑ | 平均排名 ↓ | 原始最佳能效均值 kg/kWh ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **RA-LSBO** | **1.82723** | **0.03053** | **1.83390** | **1.79028** | **1.67** | 1.816009 |
| 旧 A1 | 1.82505 | 0.03501 | 1.81092 | 1.78719 | 2.00 | **1.816146** |
| A2 | 1.78360 | 0.04353 | 1.77944 | 1.72180 | 3.83 | 1.772776 |
| A3 | 1.81777 | 0.05751 | 1.81087 | 1.74191 | 2.50 | 1.804521 |

运输效用包含低速增升奖励，奖励上限为 2%。原始能效按已评价的可行设计重新取最优值，不代表按新目标重新运行。原始能效下旧 A1 的均值高出约 0.00014 kg/kWh。

### 按评价预算比较

每个种子先计算完整算法相对对照组的提升百分比，再取六个种子的算术平均。胜负按完整算法视角记录。

| 对照组 | N16 | N32 | N48 | N64 | N64 胜 / 负 |
|---|---:|---:|---:|---:|---:|
| 旧 A1 | −0.456% | +0.125% | +0.100% | +0.134% | 3 / 3 |
| A2 | +6.287% | +3.231% | +2.682% | +2.487% | 6 / 0 |
| A3 | +0.637% | +0.178% | +0.473% | +0.597% | 5 / 1 |

![R9 Case B 旧 A1 版消融实验，平均效用和六个种子的后期收敛曲线](case-b-ablation-old-a1/RA-LSBO_R9_N64.png)

### N64 逐种子最佳可行运输效用

| 种子 | RA-LSBO | 旧 A1 | A2 | A3 |
|---|---:|---:|---:|---:|
| 104729 | **1.79028** | 1.78719 | 1.78512 | 1.78717 |
| 130363 | 1.84772 | **1.87443** | 1.72180 | 1.74191 |
| 155921 | 1.85391 | **1.86207** | 1.82279 | 1.83458 |
| 196613 | 1.82008 | 1.80477 | 1.75700 | **1.90391** |
| 230003 | **1.85816** | 1.80478 | 1.84116 | 1.85218 |
| 262147 | 1.79325 | **1.81707** | 1.77376 | 1.78686 |

### 自主评价与异常记录

每组 336 次自主评价，共 1,344 次。加上 48 次共享初始化，总计 1,392 次，重复回放 0 次。工作机本轮峰值并发为 12。

| 方法 | 可行 | 完整但违反约束 | 能量截断 | 推进功率异常 | 可行率 |
|---|---:|---:|---:|---:|---:|
| RA-LSBO | 288 | 35 | 12 | 1 | 85.71% |
| 旧 A1 | 285 | 35 | 16 | 0 | 84.82% |
| A2 | 267 | 41 | 28 | 0 | 79.46% |
| A3 | 283 | 40 | 13 | 0 | 84.23% |

种子 230003 的 RA-LSBO 第 49 次评价在下降航段检测到负轴功率，计入预算，未赋予目标值。第 50 次评价恢复正常。全部 24 条轨迹均完成 N64。六个种子的样本量有限，胜负和离散程度按描述性结果解读。

### 数据与复核

- [本页独立保存的完整 N64 归档](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/) · [原始归档提交](https://github.com/Luyi1235/RA-LSBO/commit/c31d3a92a5a05eb17d9d0b867479650a9b2fae97) · [原始实验代码](https://github.com/Luyi1235/RA-LSBO/tree/8900f7b4ee3c0dff81d46bdee262d1901bfed329)
- [实验计划](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/plan.json) · [正式报告](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/report.json) · [原始评价台账](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/calls.jsonl.gz) · [SHA-256 清单](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/SHA256SUMS.txt)
- [逐点评价轨迹](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/trajectories.csv) · [各预算结果](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/checkpoints.csv) · [配对统计](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/paired.csv) · [原始能效](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/raw_checkpoints.csv) · [原始能效配对](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/raw_paired.csv)
- [奖励权重敏感性](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/reward_sensitivity.csv) · [推进功率异常记录](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/power_rejections.json) · [自主搜索记录](case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/search.csv)

## Case B 补充实验 · 新 A1

**仅作补充，暂不用于正式消融。** 工作机复用 48 条初始评价，对 6 个种子各新增 56 次评价，共 336 次。N64 新 A1 的平均最佳可行运输效用为 1.83065，完整算法为 1.82723，双方各胜 3 次。自主评价中，新 A1 有 71 次能量早停，完整算法有 12 次。

[补充实验与逐种子结果](case-b-ablation-new-a1/README.md) · [四个检查点](case-b-ablation-new-a1/archive/results/) · [原始回执与求解器工件](case-b-ablation-new-a1/archive/worker-artifacts/) · [校验清单](case-b-ablation-new-a1/archive/SHA256SUMS.txt)

### 后续归档约定

同一页面按上表目录追加结果，保留每轮定义、代码版本和校验清单。Case A 外部对比与消融共用完整算法和初始点评价，Case B 外部对比与新 A1 补跑复用本轮完整算法和初始点评价。各检查点为累计统计，汇总时避免重复计数。
