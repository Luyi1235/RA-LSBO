# 05　三案结果与论文取数

[返回目录](README.md) · [实验协议](04_Experimental_Protocol.md) · [论据表](08_Claims.md)

2026-12-27 · 结果提交 [`8ab995dd2e5a0768678a80e86274d5e2678a05ce`](https://github.com/Luyi1235/RA-LSBO/tree/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final)。第 1 节保留早期回执示例，第 2 节为三案外部对比的正式取数入口。

<a id="receipt"></a>

## 1　供引言和方法使用的真实例子

取 Case A、种子 104729、共享初始化中三个**不同设计**。数据来自[原始分片](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/external20-five/archive/caseA/caseA-historical-001.jsonl.gz)，SHA-256 已与[归档清单](https://github.com/Luyi1235/RA-LSBO/blob/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final/external20-five/archive/SHA256SUMS.txt)核对。按键 `caseA/104729/shared/002`、`005`、`007` 取行，后两项共用相同前缀。

| 评价 | 已完成段数 | 电池端累计输出 Wh | 任务储能消耗 Wh | 对建模和可行性的含义 |
|---|---:|---:|---:|---|
| N2 | 9/11 | 48,783.52，已观测前缀 | 缺失 | 储备任务巡航段 `Reserve_Cruise` 后已超限，资源信息及未到达事件有效，终值不可用于性能监督 |
| N5 | 11/11 | 46,059.80 | 48,767.28 | 可行。电池损耗约 2,707.48 Wh，储能目标大于 47,000 Wh 仍可能可行 |
| N7 | 11/11 | 47,061.43 | 49,934.65 | 末段完成才越限。资源不通过，仍有可用的真实目标 |

图 1 应从 `row.worker_result.metrics.mission_solver_segments` 顺序读取各段 `electrical_summary[0].terminal_energy_Wh` 再累加。N2 只能画到第九段，不得为它添画真实余段。三条曲线用于解释观测状态，不构成同一架飞机的反事实比较。

## 2　正文外部对比

[三案六方法外部对比](https://github.com/Luyi1235/RA-LSBO/tree/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/external6) · [N64 主表](https://github.com/Luyi1235/RA-LSBO/blob/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/external6/n64.csv) · [四个预算](https://github.com/Luyi1235/RA-LSBO/blob/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/external6/summary.csv) · [逐种子数据](https://github.com/Luyi1235/RA-LSBO/blob/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/external6/per_seed.csv)

每案使用 RA-LSBO、ArchSBO、CBOB、logCEI、GA 和 Random Search。三张表均已按论文名单筛选，包含完整方法。以 N64 最佳可行目标为终点，报告均值 ± 样本标准差。

| 方法 | 解析 v0.4 · 任务时间 min ↓ | Case A · 储能消耗 Wh ↓ | Case B · 运输效用 ↑ |
| --- | ---: | ---: | ---: |
| **RA-LSBO** | 47.1723 ± 0.7538 | 42,620.39 ± 549.78 | 1.81993 ± 0.03646 |
| ArchSBO | 47.5126 ± 1.9354 | 42,759.75 ± 836.82 | 1.79585 ± 0.01548 |
| CBOB | 47.7934 ± 1.3505 | 44,926.04 ± 990.20 | 1.75961 ± 0.08486 |
| logCEI | 49.4494 ± 1.7084 | 44,657.63 ± 1,172.49 | 1.71837 ± 0.05704 |
| GA | 49.7908 ± 1.7091 | 44,855.74 ± 1,451.75 | 1.64896 ± 0.12890 |
| Random Search | 49.7490 ± 1.2679 | 45,570.28 ± 624.41 | 1.64391 ± 0.04682 |

解析算例的 GA 在 18/20 个种子上获得可行解，530007 和 530015 的目标留空。其余各组在 N64 均为 20/20。均值与样本标准差按取得可行解的种子计算，所有种子均计入在线可行率分母。

### 取数和讨论

- n64.csv 有 18 行。summary.csv 含 N16、N32、N48、N64 共 72 行。per_seed.csv 共 1,440 行，按 case、method、seed、budget 唯一定位。
- 各案分别解释收敛过程、完整评价与可行设计获取、最终性能和稳定性。成功种子数表示至少找到一个可行解的轨迹数，在线可行率的分母为 N9–N64 全部评价。任务完成率需要按任务是否完成另行统计。
- 同一轨迹的多个检查点相关。配对结果用于复核，正文围绕整体趋势与有工程解释的差异行文。Case B 用运输效用，载荷能效作为工程分析量。均值保留原始精度计算，展示时再舍入。

## 3　消融与溯源

[合并逐种子表](https://github.com/Luyi1235/RA-LSBO/blob/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/tables/paper_per_seed.csv) 中选取 study 为 common 和 ablation 的记录。原有 RA-LSBO 在每案复用一次。解析 Sobol 单列，三项消融按[实际定义](04_Experimental_Protocol.md)区分。[X-57 消融](https://github.com/Luyi1235/RA-LSBO/tree/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/ablation20) · [正式 A3](A3-Performance-Risk.md)

[原始来源与版本](https://github.com/Luyi1235/RA-LSBO/tree/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/sources) · [复算说明](https://github.com/Luyi1235/RA-LSBO/tree/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/tables) · [此前的阶段性结果记录](https://github.com/Luyi1235/RA-LSBO/tree/3460fa42f8a920f4ed22b377d719e373f5b21b9d/Paper/05_Results.md)
