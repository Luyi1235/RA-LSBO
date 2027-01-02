# RA-LSBO 论文工作区

**第 1 章引言 · 2026-12-28 已归档**　[中英文正文](Manuscript/Introduction.md) · [归档版本](Archive/2026-12-28-introduction/README.md) · [Word 清稿](Archive/2026-12-28-introduction/Introduction.docx) · [20 篇文献清单](Archive/2026-12-28-introduction/References.docx)

**论文框架 · 2026-12-27**

**部分观测下飞行器层级混合变量设计的风险感知潜空间贝叶斯优化**

*Risk-Aware Latent-Space Bayesian Optimization for Hierarchical Mixed-Variable Aircraft Design under Partial Observations*

[当前框架 Word 版](RA-LSBO小论文框架_20261227.docx) · [在线框架](02_Paper_Outline.md) · [论文撰写交接与章节索引](Handover.md) · [英文章节写作说明](Writing-Brief.md) · [转交写作 Agent 的指令](Handover.md#start)

**第 2 章章首及 §2.1 · 2026-12-29 已定稿**　[中英文正文](Manuscript/Methodology.md) · [中英文 Word 版](Manuscript/RA-LSBO-Methodology-2.1.3.docx)。已收录优化问题、层级混合变量的联合表示、性能感知的潜空间学习及联合设计空间中的性能代理，含式（1）至（10）。图 1 暂留占位。接续撰写 §2.2 基于部分观测的约束风险建模。按[已确认的章节结构](02_Paper_Outline.md)逐段写英文并附中文译稿。技术底稿使用旧节号，查阅时参照[节号与公式对照](Handover.md#map)。

**第 3 章 · 实验设计**　[章首中英文定稿](Manuscript/Experimental-Setup.md) · [章首 Word 版](Manuscript/RA-LSBO-Experimental-Setup-Opening.docx)

**第 4 章 · §4.1 简化电动飞机解析算例**　[4.1.1 优化算法的性能比较 · 中英文定稿](Manuscript/Results-and-Discussion-4.1.1.md) · [Word 图文稿](Manuscript/RA-LSBO-4.1.1.docx)

[4.1.2 消融实验分析 · 中英文定稿](Manuscript/Results-and-Discussion-4.1.2.md) · [Word 图文稿（图 12、13）](Manuscript/RA-LSBO-4.1.2.docx)

**第 4 章 · §4.2 X-57 多学科设计优化结果**　[4.2.1 最优构型与任务性能 · 中英文定稿](Manuscript/Results-and-Discussion-4.2.1.md) · [Word 图文稿（图 14）](Manuscript/RA-LSBO-4.2.1.docx)

[4.2.2 优化算法的性能比较 · 中英文定稿](Manuscript/Results-and-Discussion-4.2.2.md) · [Word 图文稿（图 15–19）](Manuscript/RA-LSBO-4.2.2.docx)

[图 11 可行域边界预测材料](Manuscript/Chapter-4/Feasibility-N32/README.md) · [合图 PDF](Manuscript/Chapter-4/Feasibility-N32/RA-LSBO-N32-Layouts.pdf)。图 11 的中英文论述与图题以第 4.1.1 节定稿为准。

**写作重点**　引言先说明过早固定构型为何可能排除有潜力的方案，再引出统一设计空间中的联合优化，进而讨论有限预算下如何利用部分观测。第 2.4 节介绍[性能–风险双代理架构](A3-Performance-Risk.md)。第 3.3 节定义三项消融。第 4.1.2 节报告解析算例的消融结果，第 4.2.3 节按消融项对照 X-57 两案。

## 正文外部对比 · 2026-12-27

简化电动飞机解析算例 v0.4、X-57 Case A 和 Case B 统一使用 **RA-LSBO、ArchSBO、CBOB、logCEI、GA 和 Random Search**。图例与表格均按此顺序排列，合计为本文方法和五种对照。

| 方法 | 对比设计中的作用 |
|---|---|
| RA-LSBO | 本文提出的风险感知潜空间贝叶斯优化方法 |
| ArchSBO | 面向层级混合变量的系统架构优化对照 |
| CBOB | 面向部分观测的约束贝叶斯优化对照 |
| logCEI | 经典约束贝叶斯优化基线 |
| GA | 混合变量遗传算法基线 |
| Random Search | 采用共同工程预筛的随机搜索基线 |

每案每方法 20 个种子，预算为 64 次评价，含 8 次共享初始化。第 3 章交代对照选择、实现版本和共同预算。第 4.1.1 节和第 4.2.2 节分别报告解析算例与 X-57 的外部对比结果。X-57 两案并列展示收敛曲线和终值分布，分别统计各自的目标值。按指标综合比较六种方法，仅在解释具体结果时点名个别方法。三项机制的独立贡献由 A1、A2、A3 消融考察。

[三案六方法外部对比](https://github.com/Luyi1235/RA-LSBO/tree/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/external6) · [N64 主表](https://github.com/Luyi1235/RA-LSBO/blob/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/external6/n64.csv) · [四个预算](https://github.com/Luyi1235/RA-LSBO/blob/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/external6/summary.csv) · [逐种子数据](https://github.com/Luyi1235/RA-LSBO/blob/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final/external6/per_seed.csv) · [实验协议](04_Experimental_Protocol.md) · [结果索引](05_Results.md)

## 资料导航

[三个实验的科学分工与解析模型统一协议](Experiment-Roles.md) · 解析模型已冻结为 v0.4，三案外部对比均已归档。

[第一、二章写作任务](Writing-Brief.md) · [论文写作与审校规范](Writing-Style.md) · [原始资料与批注](Sources/README.md)

| 需要查什么 | 对应文件 |
|---|---|
| 写作范围、章节顺序、三项机制与消融、引用规范 | [Handover.md](Handover.md) |
| 五页框架及早期参考文献（引言以页首归档为准） | [在线大纲](02_Paper_Outline.md) · [RA-LSBO小论文框架_20261227.docx](RA-LSBO小论文框架_20261227.docx) |
| R9 公式、核函数、数据使用和候选排序 | [方法技术底稿](Methodology.md)，按[新旧节号对照](Handover.md#map)查阅 |
| 前期 S-LSBO 的继承及公开文献 | [引用方案](Citation-plan.md) · [扩展文献线索](07_References.md) |
| 三案外部对比、X-57 技术设置与消融定义 | [实验协议](04_Experimental_Protocol.md) · [结果索引](05_Results.md) |
| 图表与证据核对 | [候选图表](06_Figures_Tables.md) · [论断边界](08_Claims.md) |

## 版本说明

本版沿用[导师批注修订版](RA-LSBO小论文框架_导师批注修订版.docx)的题目、引言、方法论、结论和参考文献。第 3 章合并两案共用的设计空间与多学科分析。第 4 章先讨论解析算例，再展示 X-57 最优构型与任务性能，随后在外部算法对比和消融实验两节中分别对照 Case A 与 Case B，最后给出巡航气动性能的 CFD 校核。

历史版本可查阅[第四轮原件](RA-LSBO小论文框架_第四轮修订版.docx)、[早期详细大纲](https://github.com/Luyi1235/RA-LSBO/blob/985f48bb89bc48ab5f7e755a8ec55db6438f5b36/Paper/02_Paper_Outline.md)、[研究定位](01_Research_Positioning.md)和[讨论清单](09_Review.md)。章节安排以[当前框架](02_Paper_Outline.md)为准。

[固定 R9 代码](https://github.com/Luyi1235/RA-LSBO/tree/4dbe9953a6984f09a44e32f82ede4f0ec46dc6f1) · [三案结果固定快照](https://github.com/Luyi1235/RA-LSBO/tree/8ab995dd2e5a0768678a80e86274d5e2678a05ce/results/r9-final)

论文框架位于 `paper/r9-methodology` 分支的 `Paper/` 目录。[实验图表](https://github.com/Luyi1235/RA-LSBO/tree/5ec40c6a7a2b199ca828109d72207dc762770366/results/r9-final/paper/visualizations)保存在结果分支。
