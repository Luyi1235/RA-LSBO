# RA-LSBO 论文工作区

**v0.1 · 2026-12-24 · 讨论稿，等待作者审定大纲**

研究对象为具有层级混合变量和分段任务评价的电动飞行器。部分设计因电池端能量越限而提前终止，完整任务的储能消耗与运输效用缺失。本文要回答的问题是，怎样使用已观测的分段能耗和到达事件，帮助有限预算下的搜索找到更好的可行方案？

**作者讨论**请先看[详细大纲](02_Paper_Outline.md)和[待定事项](09_Review.md)。**新写作 Agent** 请先读[交接文档](Handover.md)。当前可以核查文献、整理术语、审读提纲。等作者明确确认大纲版本和提交后，再按确认版执笔。

| 文件 | 查什么 |
|---|---|
| [Handover.md](Handover.md) | 工作范围、阅读顺序、写作指令、资料冲突的处理 |
| [01_Research_Positioning.md](01_Research_Positioning.md) | 题目备选、工程问题、两项拟议贡献及可反驳的问题 |
| [02_Paper_Outline.md](02_Paper_Outline.md) | 推荐章节、逐段论证、公式和图表位置、备选结构 |
| [Methodology.md](Methodology.md) | 第 2 章技术底稿，含 §2.2、学习规则、风险融合和排序依据 |
| [Citation-plan.md](Citation-plan.md) | S-LSBO 在投期间的引用方案及继承关系 |
| [04_Experimental_Protocol.md](04_Experimental_Protocol.md) | 两案定义、预算、基线、消融、缺失与统计口径 |
| [05_Results.md](05_Results.md) | 已核验的数字、原始回执示例、未纳入的实验 |
| [06_Figures_Tables.md](06_Figures_Tables.md) | 每张候选图表要回答的问题、取数要求和删留顺序 |
| [07_References.md](07_References.md) | 已定位的原始文献、适用论点、仍需补查的研究 |
| [08_Claims.md](08_Claims.md) | 论断、证据和反例，哪些结论目前需要保留条件 |
| [09_Review.md](09_Review.md) | 作者讨论清单、审稿风险和版本记录 |

## 使用哪一版资料

- **方法**按 [R9 固定代码](https://github.com/Luyi1235/RA-LSBO/tree/4dbe9953a6984f09a44e32f82ede4f0ec46dc6f1) 与实际实验回执交叉核验。仓库根目录的历史 README 和 [早期方法提纲](../docs/ra-lsbo-paper/方法章节.md) 仅供追溯。
- **数据**按 [R9 结果页固定快照](https://github.com/Luyi1235/RA-LSBO/tree/ce3d6bff56390c41d5864b036c308442f8c58a56/results/r9-final) 分组引用。该分支的小写 `paper/` 是早期六种子图表方案，与本目录职责不同。
- **写作**当前采用独立介绍性能感知 LSBO 架构的引用方案。序贯选点是算法流程。两个算例的正式 A1 定义不同。图表和章节编号均可调整。本文档未批准正文、标题、创新性优先权或最终统计方案。
