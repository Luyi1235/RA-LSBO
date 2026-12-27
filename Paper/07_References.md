# 07　文献与论点对应表

[返回目录](README.md) · [S-LSBO 引用方案及三篇完整书目](Citation-plan.md) · [大纲](02_Paper_Outline.md)

[正式外部对照](04_Experimental_Protocol.md)统一按六方法方案取用。文献检索范围宽于实验名单。

**首轮检索起点。** 下表提供原始论文和出版入口，已定位到题名及相关论点。它不等同于逐页复核后的完整参考文献表。写作 Agent 须核对原文段落、公开状态和最终版本，补齐原文页码或公式编号。暂只给出预印本入口的工作要继续寻找正式出处。

| 章节 | 直接阅读的研究 | 支撑范围与必须辨明的区别 |
|---|---|---|
| §1、§3.2、§3.2.1 | NASA [X-57 Maxwell](https://www.nasa.gov/x-57-maxwell/) 与 [X-57 分布式电推进机翼计算分析](https://ntrs.nasa.gov/citations/20170005883) | 推进布局与机翼协同设计的物理背景。本文的三种设计布局、修改后的模型和阈值须由本研究自行说明 |
| §3.2.2 | Clarke 等（2026），[RCAIDE](https://doi.org/10.1016/j.ast.2026.112328)，*Aerospace Science and Technology* | 说明多学科分析工具的范围。工具论文不验证本研究特定的模型修正或奖励假设 |
| §1、§2.2 | Gómez-Bombarelli 等（2018），[分子连续表示与性质预测](https://doi.org/10.1021/acscentsci.7b00572) | 性能辅助表示的先例。不能据此声称作者前期飞机架构的全部细节已有公开出处 |
| §2.2 | Tripp 等（2020），[Weighted Retraining](https://proceedings.neurips.cc/paper/2020/hash/81e3225c6ad49623167a4309eb4b2e75-Abstract.html) | 性能反馈影响生成表示。加权重训练与 R9 的辅助损失分别说明 |
| §2.2 | Maus 等（2022），[LOL-BO](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ded98d28f82342a39f371c013dfb3058-Abstract-Conference.html) | 结构化空间中的潜空间 BO。明确局部搜索机制和表征更新与本文的差别 |
| §1、§2.5 | Gardner 等（2014），[不等式约束 BO](https://proceedings.mlr.press/v32/gardner14.html) | 可行性感知的改进准则已有充分先例。R9 的目标排序不是 EI |
| §1、§2.3 | Hutter、Hoos 与 Leyton-Brown，[删失响应 BO](https://arxiv.org/abs/1310.1947) | 使用受限响应而非丢弃记录的近邻工作。比较其目标删失与这里的分段资源观察、缺失性能 |
| §1、§2.3 | Stenger 等，[控制器调参中的早停 BO](https://arxiv.org/abs/2501.11532) | 研究中途结束与未完成回合。核对其停止准则与基于物理资源越限的区别，避免宣称首次利用提前终止反馈 |
| §1、§2.3、§3.3 | Wang 与 Li（AAAI 2024），[CBOB](https://ojs.aaai.org/index.php/AAAI/article/view/29488) · [作者稿](https://arxiv.org/abs/2312.03212) | 已处理部分可观测约束与平衡改进。逐项比较事件、定量约束和阶段序列的利用。原文收敛分析不能转移给 R9 |
| 拓展阅读 | Tian 等（ICML 2024），[BE-CBO](https://proceedings.mlr.press/v235/tian24g.html) | 物理可行域边界探索已有代表性方法。区分显式近边界优化与 R9 的分组排序调整 |
| §1、§2.4、§3.3 | Bussemaker（2023），[SBArchOpt](https://doi.org/10.21105/joss.05564) 与 Bussemaker 等（2024），[系统架构与隐藏约束](https://doi.org/10.2514/6.2024-4401) | 分开引用软件与算法工作。层级变量、隐藏约束和架构 BO 已有研究基础。具体 KPLS 选择及回退按本项目版本披露 |
| 拓展阅读 | Eriksson 与 Poloczek（2021），[SCBO](https://proceedings.mlr.press/v130/eriksson21a.html) | 说明可扩展约束 BO 的方法来源，并标明混合设计域和预检适配 |
| §3.3 | Ament 等（2023），[LogEI 系列](https://proceedings.neurips.cc/paper_files/paper/2023/file/419f72cbd568ad62183f8132a3605a2a-Paper-Conference.pdf) | 改进准则在对数空间的数值处理。具体在线 logCEI 以实验实现为准 |
| §3.3 | Holm（1979），[多重检验的序贯校正](https://www.jstor.org/stable/4615733) | 仅在实际采用并明确比较族时引用。当前尚未锁定统计检验 |

## 写作 Agent 优先补查

1. 近五年飞行器总体设计、结构与多学科优化中的昂贵约束评价、设计中止和跨构型代理研究。优先核读与电动航空任务最接近的案例，记录它们对未完成运行的处理。
2. 资源路径、连续部分观测、单边删失和隐藏约束方法的区别。逐篇记录“何时停止、哪些量可见、模型训练对象、哪些结论对本文不成立”。
3. 按实际使用部件补查 MMD 正则、区间 GP 与期望传播、概率校准、对数意见池及优化基准报告规范。通用方法的来源与 R9 自行选择的权重分开说明。
4. 根据投稿时状态核对相关在审稿、匿名要求与期刊规则。引用已发表的一般性工作不替代对自有前期研究的说明。不要复用未获确认的原图、表或段落。

**记录模板**　每项保留“拟写句子、书目信息、原文位置、支持范围、关键差异、核验日期”。题目相似或摘要中出现关键词不构成对具体公式的证明。找不到依据时标明待核，删除暂无法支撑的优先权措辞。
