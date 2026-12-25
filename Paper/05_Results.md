# 05　可引用数据与待核验结果

[返回目录](README.md) · [实验协议](04_Experimental_Protocol.md) · [论据表](08_Claims.md)

**截至 2026-12-24 的交接快照。** 以下为复核基准，不能直接替代定稿主表。[结果页](https://github.com/Luyi1235/RA-LSBO/tree/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final)提交为 `ce3d6bff56390c41d5864b036c308442f8c58a56`。本次从逐种子检查点表复算描述统计，并核对一个原始分片。未重新逐条审计全部求解工件，也未运行新增物理评价。

<a id="receipt"></a>

## 1　供引言和方法使用的真实例子

取 Case A、种子 104729、共享初始化中三个**不同设计**。数据来自[原始分片](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/external20-five/archive/caseA/caseA-historical-001.jsonl.gz)，SHA-256 已与[归档清单](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/external20-five/archive/SHA256SUMS.txt)核对。按键 `caseA/104729/shared/002`、`005`、`007` 取行，后两项共用相同前缀。

| 评价 | 已完成段数 | 电池端累计输出 Wh | 任务储能消耗 Wh | 对建模和可行性的含义 |
|---|---:|---:|---:|---|
| N2 | 9/11 | 48,783.52，已观测前缀 | 缺失 | 储备任务巡航段 `Reserve_Cruise` 后已超限，资源信息及未到达事件有效，终值不可用于性能监督 |
| N5 | 11/11 | 46,059.80 | 48,767.28 | 可行。电池损耗约 2,707.48 Wh，储能目标大于 47,000 Wh 仍可能可行 |
| N7 | 11/11 | 47,061.43 | 49,934.65 | 末段完成才越限。资源不通过，仍有可用的真实目标 |

图 1 应从 `row.worker_result.metrics.mission_solver_segments` 顺序读取各段 `electrical_summary[0].terminal_energy_Wh` 再累加。N2 只能画到第九段，不得为它添画真实余段。三条曲线用于解释观测状态，不构成同一架飞机的反事实比较。

## 2　外部对比的已核验范围

固定来源为[五方法原始归档](https://github.com/Luyi1235/RA-LSBO/tree/f6f582362ca0001181a720e7e46dc86a7a7c3f71/results/r9-external20-five-n64-9b79a77e51)。复核表为 [Case A](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/external20-five/archive/caseA/external_checkpoints.csv)、[Case B](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/external20-five/archive/caseB/external_checkpoints.csv)和 [B 原始能效](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/external20-five/archive/caseB/raw_checkpoints.csv)。每张表含 20 种子 × 5 方法 × 4 节点，共 400 行。B 原始能效为同一批已评价设计的重评分，不能另计轨迹。

以下是 N64 各种子最佳可行值的均值 ± 样本标准差。所有方法在两案此节点均有 20 个有效种子。

| 方法 | A 储能消耗 Wh ↓ | B 运输效用 ↑ | B 原始能效 kg/kWh ↑ |
|---|---:|---:|---:|
| RA-LSBO | 42,620.39 ± 549.78 | 1.81993 ± 0.03646 | 1.81497 ± 0.03898 |
| 在线 logCEI | 44,657.63 ± 1,172.49 | 1.71837 ± 0.05704 | 1.70809 ± 0.05825 |
| SCBO 适配版 | 45,291.33 ± 545.69 | 1.68578 ± 0.03406 | 1.67616 ± 0.03557 |
| 混合变量 GA | 44,855.74 ± 1,451.75 | 1.64896 ± 0.12890 | 1.63197 ± 0.12531 |
| 随机搜索 | 45,570.28 ± 624.41 | 1.64391 ± 0.04682 | 1.63073 ± 0.04634 |

**种子内严格胜出。** 每个种子分别取其他四个对照在 N64 的最好值，与同种子的 RA-LSBO 对比。这个参照随种子改变。Case A 由 GA 获胜的种子是 330017 和 350003。对照增加时必须重新计算下表。

| 比较 | 原 6 个 | 新增 14 个 | 全 20 个 |
|---|---:|---:|---:|
| A 的 N64 对 N64 | 6/6 | 12/14 | 18/20 |
| B 的 N64 对 N64 | 6/6 | 14/14 | 20/20 |
| A 的 N32 对 N64 | 6/6 | 9/14 | 15/20 |
| B 的 N32 对 N64 | 6/6 | 14/14 | 20/20 |

**不能略去的分母变化。** N16 时 A 案 RA-LSBO、在线 logCEI、SCBO、GA 各有 19/20 个种子已有可行解，随机搜索为 18/20。各方法缺失的种子并不完全相同。RA-LSBO 在 130363 没有可行值，在线 logCEI、SCBO 和 GA 在 380041 没有可行值。此节点两方法间的有效配对数可能小于 19。

## 3　历史消融与补充试验

[20 种子原消融归档](https://github.com/Luyi1235/RA-LSBO/tree/a3b1310b49b83af623484fa0ca09a8fa745b7f07/results/r9-final/ablation20)中的 A3 为旧定义。下表为历史六种子结果。新 A3 采用[移除过程风险引导](A3-Performance-Risk.md)的定义，待独立运行和核验。

按 [A 正式检查点](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/case-a-ablation/caseA-n64/ablation_checkpoints.csv)、[B 正式检查点](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/checkpoints.csv)分别复算。各有 96 行。以下只展示 N64 均值和完整方法相对各对照的胜负。

| 组别 | Case A 储能消耗 Wh ↓ | 完整方法胜/负 | Case B 运输效用 ↑ | 完整方法胜/负 |
|---|---:|---:|---:|---:|
| 完整方法 | 42,458.58 | — | 1.82723 | — |
| A1，A 用新定义，B 用旧定义 | 42,976.47 | 4/2 | 1.82505 | 3/3 |
| A2，分支内风险学习 | 43,608.48 | 6/0 | 1.78360 | 6/0 |
| 旧 A3，移除到达头 | 42,608.45 | 2/4 | 1.81777 | 5/1 |

- A2 是这组小样本中方向最一致的干预。A 案相对旧 A3 的平均优势约 150 Wh，但种子 130363 单独贡献约 2,273 Wh。仅用于敏感性说明，若剔除此种子，其余五种子平均反向约 275 Wh。主分析保留全部六种子。
- B 案完整方法与旧 A1 各胜三次。按[原始能效](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/raw_checkpoints.csv)重排，两者均值约为 1.816009 和 1.816146 kg/kWh，差异极小且方向变化。
- [B 案新 A1 补充页](https://github.com/Luyi1235/RA-LSBO/tree/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/case-b-ablation-new-a1)报告新 A1 的效用均值为 1.83065，完整方法为 1.82723，各胜三次。该页所列主动评价的能量早停为 71 和 12 次。新 A1 的 71 次中有 68 次集中在两个种子。平均终值与搜索过程应分开陈述，不替换 B 案正式 A1。

## 4　接收下一批结果时

| 对象 | 本快照能证明什么 | 进入论文比较前补什么 |
|---|---|---|
| 两案正式 A3 | 已交付独立运行入口，待核验结果 | 核对 40 条轨迹、共享 N8、2,240 个在线评价位、风险隔离与配对表。旧 A3 数据不代入 |
| ArchSBO | 有早期 Case A 适配结果及另一个 KPLS 复核协议 | 版本分开，核实恢复前后回执、未完成数、拒绝与随机回退。训练耗时不能由总选点时间推断 |
| CBOB、BE-CBO | 有固定版本的接入、预算和适配说明 | 按各案方法核对环境、20 种子与 N64 回执，补有效样本数、物理时间、原生搜索与外层回退 |
| 代表飞机 | 已有可追溯的 `candidate_id` 和可行设计记录 | 核验原机与优化机评价口径，检查实际几何和可视化版本 |

更新时记录新结果提交、数据表相对路径、目标列、筛选条件、单位、有效分母和复算人。旧表保留原来的比较范围。本文档只描述固定归档中可核实的状态，不推断实时服务器进度。
