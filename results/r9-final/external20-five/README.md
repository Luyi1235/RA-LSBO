# R9 外部对比 · Case A 与 Case B · 20 种子

[返回最终实验结果](../README.md) · [固定来源提交](https://github.com/Luyi1235/RA-LSBO/tree/f6f582362ca0001181a720e7e46dc86a7a7c3f71/results/r9-external20-five-n64-9b79a77e51) · [实验协议](https://github.com/Luyi1235/RA-LSBO/blob/9b79a77e51aace9ad2d10f7f32c87264796cfbbf/experiments/x57_arch/EXTERNAL20.md) · [总报告](archive/report.json) · [校验清单](archive/SHA256SUMS.txt)

**本版包含 RA-LSBO 和四个外部基线。** 两个算例各完成 20 个配对种子、100 条 N64 轨迹。ArchSBO 尚未纳入，完成后再单独发布包含它的比较。消融实验的算法定义和统计范围保持原样。

## N64 的最优可行设计

Case A 固定载荷为 41 kg，最小化任务储能消耗。Case B 以冻结的 R9 运输效用为主指标，另按未加增升奖励的载荷能效重排已有设计。表中为各轨迹的最佳可行值在 20 个种子上的均值。改善率以同种子的对照值为分母，逐种子计算后取平均。胜负均从 RA-LSBO 视角统计。

| 对照方法 | A 能耗 Wh ↓ | 节能率 | A 胜 / 负 | B 运输效用 ↑ | 效用增幅 | B 胜 / 负 | B 原始能效 kg/kWh ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RA-LSBO** | **42,620.39** | — | — | **1.81993** | — | — | **1.81497** |
| 在线 logCEI | 44,657.63 | 4.50% | 20 / 0 | 1.71837 | 6.01% | 20 / 0 | 1.70809 |
| SCBO 适配版 | 45,291.33 | 5.88% | 20 / 0 | 1.68578 | 7.99% | 20 / 0 | 1.67616 |
| 混合变量 GA | 44,855.74 | 4.88% | 18 / 2 | 1.64896 | 11.04% | 20 / 0 | 1.63197 |
| 随机搜索 | 45,570.28 | 6.45% | 20 / 0 | 1.64391 | 10.78% | 20 / 0 | 1.63073 |

Case A 的种子 330017 和 350003 由混合变量 GA 取得最低能耗。Case B 按原始能效重排后，RA-LSBO 在全部 20 个种子上仍排名第一。重排沿用已评价的设计，没有更换优化目标重新运行。

## 开发种子与独立种子

每个种子内取四个基线在 N64 的最佳可行结果作为参照。下表记录 RA-LSBO 在指定预算下严格优于该参照的种子数。N32 和 N64 均包含 8 个共享初始点。跨预算比较是对已完成轨迹的回顾性分析，不能据此推算实际运行时间。

| 比较 | 原 6 个开发种子 | 新增 14 个独立种子 | 全部 20 个种子 |
|---|---:|---:|---:|
| Case A · N64 对 N64 | 6/6 | 12/14 | 18/20 |
| Case A · N32 对 N64 | 6/6 | 9/14 | 15/20 |
| Case B · N64 对 N64 | 6/6 | 14/14 | 20/20 |
| Case B · N32 对 N64 | 6/6 | 14/14 | 20/20 |
| Case B 原始能效 · N32 对 N64 | 6/6 | 14/14 | 20/20 |

## 数据索引

| 指标 | N16 / N32 / N48 / N64 | 全部配对 | 开发种子 | 独立种子 |
|---|---|---|---|---|
| Case A 能耗 | [逐种子](archive/caseA/external_checkpoints.csv) | [20 种子](archive/caseA/external_paired.csv) | [6 种子](archive/caseA/external_paired_old.csv) | [14 种子](archive/caseA/external_paired_new.csv) |
| Case B 运输效用 | [逐种子](archive/caseB/external_checkpoints.csv) | [20 种子](archive/caseB/external_paired.csv) | [6 种子](archive/caseB/external_paired_old.csv) | [14 种子](archive/caseB/external_paired_new.csv) |
| Case B 原始能效 | [逐种子](archive/caseB/raw_checkpoints.csv) | [20 种子](archive/caseB/raw_paired.csv) | [6 种子](archive/caseB/raw_paired_old.csv) | [14 种子](archive/caseB/raw_paired_new.csv) |

- **Case A**　[逐点评价](archive/caseA/external_trajectories.csv) · [算例报告](archive/caseA/report.json) · [完整台账分片](archive/caseA/)
- **Case B**　[逐点评价](archive/caseB/external_trajectories.csv) · [算例报告](archive/caseB/report.json) · [完整台账分片](archive/caseB/)
- **追溯信息**　[计划、隔离记录与交接清单](archive/plans/) · [归档脚本](archive/archive_external20_five.py) · [源数据说明](archive/README.md)

## 评价计数与版本

每个算例、每个种子包含 8 次共享初始化和 5 × 56 次自主评价，共 288 条不同评价记录。两算例共 11,520 条，其中历史六种子 3,456 条、服务器 7,367 条、工作机 697 条。新增种子贡献 8,064 条。原六种子已计入总数，勿与早期归档相加。

逐点 CSV 将共享初始化展开到每种算法，合计 12,800 行。去重后的台账按评价位置统计，超时原始尝试作为恢复证据保留，未重复计为优化观测。归档过程没有新增物理评价。

- 源提交 `f6f582362ca0001181a720e7e46dc86a7a7c3f71`
- 代码提交 `9b79a77e51aace9ad2d10f7f32c87264796cfbbf`
- 历史结果提交 `27625f66eef2515ffb940103f5631e2fe28f33f1`
- [archive/](archive/) 与源提交的结果目录共享 Git 树 `30a5259393d8949259066b7506e169c3280443e8`。可在该目录运行 `sha256sum -c SHA256SUMS.txt` 核验原始文件。
