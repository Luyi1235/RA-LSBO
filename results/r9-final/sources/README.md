# 数据来源与版本

[返回总页](../README.md) · [固定提交和目录标识](versions.json) · [取数说明](../tables/README.md)

本目录按原始运行批次保留全部方法。论文取数使用[六方法专表](../external6/)，另两种方法见[单独存档](../additional/)。各批次重复的 RA-LSBO 参照不重复计入轨迹数。

## 解析算例

[外部对比](analytical-external/) 共 140 条外部轨迹、7,840 次在线评价，共用 160 个初始观测。原始归档 98fefa53 提供 120 条轨迹，含原版 GA 的 20 条。[SCBO v3](https://github.com/Luyi1235/RA-LSBO/tree/6d3c8bd79bfb05921b018bb388384ae101d6230a/experiments/analytical_v04_ga_scbo) 提供其余 20 条轨迹，整体替换初版 SCBO。两批数据的执行记录和代码指纹见[归档说明](analytical-external/README.md)。20 条完整方法轨迹复用[解析冻结版](../analytical-v04/)。论文统一表由[复算脚本](../rebuild.py)生成。ArchSBO 兜底计数更正见[审计说明](../analytical20/README.md)。

## X-57

| 来源 | 本版用途 | 结算位 |
|---|---|---:|
| [reference](reference/) | RA-LSBO、logCEI、SCBO adapted、GA、随机搜索 | 11,200 在线，另有 320 个共享初始观测 |
| [ArchSBO](ArchSBO/) | 两案 KPLS40，含四个检查点、选点记录和评价分片 | 2,240 在线 |
| [CBOB](CBOB/) | 两案 CBOB，含提案及异常审计 | 2,240 在线 |
| [A12](A12/) | 原 20 种子正式消融中 A1、A2 的分片、索引与检查点 | 4,480 在线 |
| [A3](A3/) | 独立运行的过程风险决策消融 | 2,240 在线 |

[ArchSBO 固定提交](https://github.com/Luyi1235/RA-LSBO/tree/2a78937028583168749dd8f170915b1368fa22c0/results/r9-archsbo-kpls40-n64-c02e4d3345) 中的 RA-LSBO 轨迹与共享起点沿用 reference，仅计入一次。按预算查看 [Case A](ArchSBO/caseA/) 与 [Case B](ArchSBO/caseB/)。

reference、ArchSBO、CBOB 和 A3 的目录与来源提交的 Git 树逐一相同。A12 只保留与正式两组对应的原始分片和共享起点。检查点、评价索引和校验清单按保留方法重新生成。A12 的原始混合计划与历史版本可按 versions.json 中的固定提交追溯。Case A 的 390001 在 A1 的 N54 和 N55 经核验以缺失反馈结算。所有分片均按 Git 对象保留，未重新运行求解器。

2026-12-26 整理时撤下六种子单独展示、过期消融及其统计图表。完整前六个种子仍保留在正式 20 种子中。历史结果保留在独立来源提交。解析模型继续使用[固定 v0.4](../analytical-v04/)，其复现目录中的 v0.3 仅用于版本对照。
