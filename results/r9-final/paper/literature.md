# 文献依据与原图索引

[返回绘图说明](README.md) · [当前数值表](../tables/x57_n64.csv) · [返回 R9 结果](../README.md)

本次按研究问题选取方法原文、工业设计应用及统计指南。重点核对作者在图表中实际统计了什么，哪些做法适用于有条件变量、截断评价和六个配对种子的 R9。以下是针对性文献调研，未做系统综述或穷尽性文献计量。图号以链接版本为准。所有预览使用 R9 数据重新绘制，未复制论文图片。

## 一、目标质量、预算与消融

| 参考文献与原图 | 原文实际展示 | R9 的采用方式和差异 |
|---|---|---|
| [1] Ament, Daulton, Eriksson, Balandat & Bakshy, *Unexpected Improvements to Expected Improvement for Bayesian Optimization*, NeurIPS 2023. [论文页](https://proceedings.neurips.cc/paper_files/paper/2023/hash/419f72cbd568ad62183f8132a3605a2a-Abstract-Conference.html) · [Fig. 4](https://arxiv.org/pdf/2310.20708#page=8) | 在四个有黑箱约束的工程问题上，以函数评价次数为横轴，画已发现的最佳可行目标。 | F1 的核心指标和分面布局。各算例保留自己的量纲，不把两个目标归一成一个分数。原图为方法对照先例，仓库使用的是经筛选的在线 logCEI 实现。 |
| [2] Eriksson & Poloczek, *Scalable Constrained Bayesian Optimization*, AISTATS 2021. [论文页](https://proceedings.mlr.press/v130/eriksson21a.html) · [Fig. 2](https://proceedings.mlr.press/v130/eriksson21a/eriksson21a.pdf#page=6) · [Table 1](https://proceedings.mlr.press/v130/eriksson21a/eriksson21a.pdf#page=7) · [Fig. 5](https://proceedings.mlr.press/v130/eriksson21a/eriksson21a.pdf#page=8) | 工程基准与模块消融都按评价次数作图。多点优化另报找到可行解的运行数和解质量统计。 | F1 上下两排、补充表中首次可行位置及成功运行数。SCBO* 为本项目适配版。论文中避免把一次可行评价等同于一次成功运行。 |
| [3] Priem et al., *An efficient application of Bayesian optimization to an industrial MDO framework for aircraft design*, AIAA AVIATION 2020. [Fig. 3 与正文](https://arxiv.org/pdf/2006.08434#page=8) · [Figs. 4–5](https://arxiv.org/pdf/2006.08434#page=10) · [Fig. 6](https://arxiv.org/pdf/2006.08434#page=12) | 报告多次运行的最佳有效值均值及标准差，区分评价次数和时间。采用平行坐标显示多个设计变量和设计状态。 | F1 与 T2/T3 用均值和样本标准差。F4 只画各个种子的最终可行设计。原文的无可行解罚值与保密缩放没有移植到 R9。 |
| [4] Priem, Bartoli, Diouane & Sgueglia, *Upper Trust Bound Feasibility Criterion for Mixed Constrained Bayesian Optimization with Application to Aircraft Design*, Aerospace Science and Technology 105, 105980, 2020. [DOI](https://doi.org/10.1016/j.ast.2020.105980) · [摘要](https://arxiv.org/abs/2005.05067) | 混合变量、可行域探索和概念构型设计的直接近邻。 | 用于解释为什么需要同时关注可行性和工程构型。仅据摘要确认研究范围，不用它为具体图号、阈值或统计量背书。 |
| [5] Beiranvand, Hare & Lucet, *Best practices for comparing optimization algorithms*, Optimization and Engineering, 2017. [固定目标与固定成本的讨论](https://arxiv.org/pdf/1709.08242#page=10) | 区分给定目标下的成本和给定成本下的解质量。 | R9 只有两个相关工程任务，没有已知全局最优，优先比较固定评价预算下的最佳可行值。不以本轮最佳值代替真最优。 |

## 二、可行性、隐藏约束和提前终止

| 参考文献与原图 | 原文实际展示 | R9 的采用方式和差异 |
|---|---|---|
| [6] Gardner et al., *Bayesian Optimization with Inequality Constraints*, ICML 2014. [Table 1](https://proceedings.mlr.press/v32/gardner14.pdf#page=5) · [Fig. 4](https://proceedings.mlr.press/v32/gardner14.pdf#page=6) | 在优化效果之外，报告不可行采样百分比，并给出跨运行的均值和标准差。 | F3 和 T2/T3 分开呈现可行结果和最优值。R9 另分能量早停与异常，早停率不能作为所有不可行评价的比例。 |
| [7] Guidetti et al., *Advanced Manufacturing Configuration by Sample-Efficient Batch Bayesian Optimization*, IEEE Robotics and Automation Letters, 2022. [DOI](https://doi.org/10.1109/LRA.2022.3208370) · [Fig. 3](https://www.research-collection.ethz.ch/server/api/core/bitstreams/4128b026-6e97-42de-9b85-81b9743d0325/content#page=6) · [Table III](https://www.research-collection.ethz.ch/server/api/core/bitstreams/4128b026-6e97-42de-9b85-81b9743d0325/content#page=8) | 联合报告目标、评价数和可行样本比例。 | 直接支持 F3 左列的可行评价率。在 R9，八个共享初始点不归功于任何选点策略。 |
| [8] Marco et al., *Excursion Search for Constrained Bayesian Optimization under a Limited Budget of Failures*. [Fig. 2(b)](https://arxiv.org/pdf/2005.07443#page=7) | 将优化质量与剩余失败预算的演化并列。 | F3 右列以已记录的能量早停次数和比例刻画预算去向。R9 没有额外失败预算，不使用原文的剩余预算或安全保证。 |
| [9] Bussemaker, *System Architecture Optimization: Function-Based Modeling, Optimization Algorithms, and Multidisciplinary Evaluation*, TU Delft 博士论文, 2025. [§2.4、Tables 2.16–2.17 与 Fig. 2.6 附近讨论](https://pure.tudelft.nl/ws/portalfiles/portal/244627514/Bussemaker2025_System_Architecture_Optimization.pdf#page=86) · [DOI](https://doi.org/10.4233/uuid:246b18f9-1f8c-4ff7-b824-2b1786cf9d14) | 对架构优化中的隐藏约束策略，分别检查优化表现和失败率，指出失败率下降可能伴随探索减少。 | 解释为什么 F3 不能独立决定方法排名。R9 的能量早停有物理判据，不能按求解器故障解读。 |
| [10] Hutter, Hoos & Leyton-Brown, *Bayesian Optimization With Censored Response Data*, 扩展稿 2013. [Fig. 3 与 Table 1](https://arxiv.org/pdf/1310.1947#page=6) | 对比利用截断与未利用截断的算法配置过程，用终值分布和中位数检验效果。 | A1 对照应同时展示结果分布。原文研究运行时间截断，R9 则有能量下界和任务到达事件。六对数据用 F2 的逐点差值图保留配对。 |
| [11] Stenger et al., *Early Stopping Bayesian Optimization for Controller Tuning*, CDC 2024, [Fig. 4](https://arxiv.org/pdf/2501.11532#page=6) | 同一硬件实验分别按时间和试验次数展示表现。 | 说明两种成本口径的差别。工作机和服务器的并发、平台、复用记录不同，R9 不从早停数直接推导时间加速比。 |
| [12] von Rohr et al., *Local Bayesian optimization for controller tuning with crash constraints*, at – Automatisierungstechnik 72, 2024. [Figs. 4–5](https://publications.rwth-aachen.de/record/985397/files/985397.pdf#page=8) | 用细线保留独立运行，并展示具体评价及异常发生的位置。 | S1 的细线直接借鉴这种展示。原文粗线用中位数，R9 用均值以对应主表。S3 按评价序号绘制原始分类事件，属于诊断展示。 |

## 三、配对展示与统计边界

| 参考文献与位置 | 在 R9 中的用途 |
|---|---|
| [13] Weissgerber et al., *Beyond Bar and Line Graphs: Time for a New Data Presentation Paradigm*, PLOS Biology, 2015. [Fig. 2](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002128#pbio-1002128-g002) | 小样本的均值柱形图会掩盖配对结构。F2 采用每对的原始差，F3 展示六个种子。此文支持作图原则，未提供 BO 基准。 |
| [14] NIST Technical Note 2106, *Comparing Instruments*, 2020. [§4.2.2](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2106.pdf) | 按非零配对差的正负号，计算精确双侧符号检验。检验忽略幅度，须与效应大小同时阅读。 |
| [15] Derrac et al., *A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms*, Swarm and Evolutionary Computation, 2011. [多重比较与 Holm 调整](https://sci2s.ugr.es/sites/default/files/ficherosPublicaciones/1374_2011-Derrac-SWEVO.pdf#page=14) | 采用 Holm 控制同一组比较的家族错误率。本文只对各算例内部的种子配对做探索性检验，不把种子当作不同的基准问题。 |

## 四、半预算比较与达到参照水平的评价次数

| 参考文献与位置 | 原文实际展示 | R9 如何使用 |
|---|---|---|
| [16] Hansen et al., *COCO: Performance Assessment*, 2016. [评估说明](https://numbbo.github.io/coco-doc/perf-assessment/) · [论文](https://arxiv.org/abs/1605.03560) | 区分固定预算和固定目标两种读取轨迹的方法，介绍依据参考运行确定目标及达标评价次数的经验累积分布。 | P1 固定评价预算，P2 下排用达到参照质量所需的评价次数。R9 画每个算例的六个匹配种子，纵轴用实际达标数。不跨问题使用 COCO 的汇总运行时间。 |
| [17] Willemsen, van Nieuwpoort & van Werkhoven, *Bayesian Optimization for auto-tuning GPU kernels*, PMBS 2021. [DOI](https://doi.org/10.1109/PMBS54543.2021.00017) · [分析与 Fig. 4](https://pure.uva.nl/ws/files/71693538/Bayesian_Optimization_for_auto_tuning_GPU_kernels.pdf#page=10) | 以 EI 在 220 次评价后的表现为参照，观察其他方法经多少次评价首次达到或超过这一水平。 | P2 最直接的应用先例。R9 的阈值来自相同初始化下全部外部算法的 N64 结果。另逐一给出各方法的比较，不挑选某个较弱算法当作唯一门槛。 |
| [18] Moré & Wild, *Benchmarking Derivative-Free Optimization Algorithms*, SIAM Journal on Optimization, 2009. [DOI](https://doi.org/10.1137/080724083) · [§2 与 Figs. 2.2、5.1](https://www.mcs.anl.gov/~wild/dfo/benchmarking/ceperf.pdf#page=11) | 用随评价预算增加而达到规定改善要求的测试问题比例展示求解进展。 | P2 借鉴累计达标曲线的读法。这里重复单位为同一任务的不同种子，不能将其称为跨基准问题的 data profile，也不以变量数缩放预算。 |

**将文献方法用于本研究时的选择。** P1 和 P3 上排沿用 [1–3] 的最佳可行值轨迹。P1、P2 和 P3 的点图用 [13] 的小样本展示原则保留种子与配对信息。P2 使用 [5、16–18] 的评价预算与首次达标视角。N32 与 N64 是现有试验的两个检查点。每个种子取四种对照中表现最好的 N64 可行值作为补充参照，是本研究的回顾性设定。图中报告的是原始评价次数和常规相对改善，未构造复合分数。

## 取舍

- 先固定 N64 与最佳可行目标，再看可行率、早停率和构型。对照结果与失败成本分别报告，避免人为赋权后抵消。
- 论文图中的符号、颜色、排列和是否叠加误差带属于本项目的制图选择。能量早停是存档中的工程事件，报告的是次数与比例。不会将它命名为通用的新性能指标。
- 两个算例共享相近的飞机模型。跨构型风险共享的证据来自 A2 的受控消融。仅凭最终构型分布不能推断迁移机制，也不能外推到其他机型。
