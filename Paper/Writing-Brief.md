# RA-LSBO 第 1、2 章英文初稿写作说明

[作者确认稿](RA-LSBO小论文框架_20261227.docx) · [交接及节号对照](Handover.md#map) · [技术底稿](Methodology.md) · [第三项创新及正式 A3](A3-Performance-Risk.md)

[写作与审校规范](Writing-Style.md) · [带批注 Word、前期英文稿及规范截图](Sources/README.md) · [可搜索批注](Sources/Comments.md)

## 本轮任务

完成可供共同审阅的 **1 Introduction** 和 **2 Methodology** 英文论文正文。独立用英文构思、撰写和通读修订两章，再将定下来的英文稿完整翻译为中文。保留确认稿的题目、研究边界、三项贡献和方法论三级标题。引言中的加粗句提示论证方向，实际段数、文献数量和展开篇幅由论证需要决定。第 3 至 5 章沿用原框架，本轮暂缓摘要、实验结果和结论。

## 先弄清研究，再动笔

1. 阅读本目录的 [README](README.md)、作者确认稿、[交接文档](Handover.md)及 [S-LSBO 引用方案](Citation-plan.md)。参照[资料目录](Sources/README.md)中的两轮 Word 批注和 S-LSBO 英文现稿的引言、方法总述与关键小节。学习论文如何从工程问题引出具体建模要求，独立组织本稿文字。S-LSBO 的贡献集中在设计表示与性能监督。RA-LSBO 从同一构型的不同评价可能留下不同信息这一事实出发，研究可用观测如何影响相关构型的风险估计与后续选择。
2. 将 [Methodology.md 的旧节号](Handover.md#map)映射到确认稿。循底稿末尾的代码索引，按[固定 R9 实现](https://github.com/Luyi1235/RA-LSBO/tree/4dbe9953a6984f09a44e32f82ede4f0ec46dc6f1)核对表示、观测筛选、风险建模、融合、阶段切换和排序。结合 [A3 说明](A3-Performance-Risk.md)、[实验协议](04_Experimental_Protocol.md)、[结果索引](05_Results.md)与[论断边界](08_Claims.md)理解每个实验能回答的问题。以代码和回执核实实际实现，章节安排以确认稿为准。
3. 动笔前自行梳理一次评价的数据流。分别跟踪完整可行、完整不可行、工程提前中止和仅有事件记录的样本。逐项判断观测到了什么、哪些模型能更新、哪些信息能传给相关构型、后续哪个决策会改变。将求解异常和工程越限分开判断。把需要作者确认的差异记入文后核验表，继续撰写有充分证据的内容。

## 引言的论证与过渡

从飞行器概念设计的普遍决策出发。构型决定下层参数的含义与激活范围，参数匹配又会改变构型的性能排序。说明过早固定构型排除了哪些可选方案，为什么后续尺寸调整只能在所选构型的可行域内改进。以此引出统一设计空间中的联合优化。用短例说明条件激活时，先交代适用的飞机或系统类型。X-57 的具体任务和阈值留在实验章。

以下三处需要完整的因果推理。英文句子仅示范衔接，按相邻段落改写，正文中自然展开。

### 从评价成本到跨构型共享

比较构型的潜力需要在各自的有效参数域内评价多组设计。单次多学科分析的成本限定总预算，搜索还须兼顾构型间探索与构型内参数调整。即使 BO 集中采样，许多候选分支尤其是新分支仍只积累少数观测。指出仅靠这些局部数据预测性能变化的困难，再引出层级核和性能感知表示分别怎样传递信息。

> Each multidisciplinary analysis draws on the same evaluation budget, whether it explores a new configuration or refines the sizing of an existing one. As the search spans more configurations, many branches may receive only a few evaluations. Observations from related configurations can then help estimate how performance varies within a sparsely sampled branch.

避免假定预算均分。可用每个分支的样本数量解释局部信息有限，无需引入新的性能指标。

### 从共享性能到利用部分观测

明确共享的对象。一次成功评价可以为目标模型提供性能标签。有些评价在目标计算之前中止，却已经提供约束观测。若只保留完整记录，反复中止的区域可能像尚未探索的区域一样缺少数据。进一步说明相关构型失去预警后，优化器为何可能重复消耗评价预算。区分单次评价中响应缺失与整个设计域中的采样稀疏。

> A performance surrogate can transfer information across configurations whenever an evaluation yields a usable objective value. In a sequential multidisciplinary analysis, a constraint violation may become apparent before the objective is available. The analysis has then identified a limit on the design, and that observation may also inform the assessment of related configurations.

由此评述隐藏约束、部分观测、提前中止、约束 BO 与跨构型建模。逐项比较已有工作能观测什么、建模什么、信息能传到哪里。解释在工程过程量与设计目标具有不同物理含义时，哪些定量证据仍可利用，以及保留构型差异的必要性。

### 从引言收束到方法论开篇

引言末段把问题落在同一次评价对性能学习和风险学习的不同价值上，按 §2.2、§2.3、§2.4 对应三项贡献。第 2 章沿用相同的设计对象，用一次评价的输入、可能返回的响应和后续用途来定义问题。章首给出总体框架及图示，随即进入 §2.1。两段各自推进一步，避免重复列贡献。

> **End of Section 1.** The design decision therefore depends on both the performance a configuration could achieve and the evidence that its evaluation will reach a feasible outcome. RA-LSBO uses the available responses from each analysis to estimate these quantities across related configurations.
>
> **Opening of Section 2.** Consider an aircraft configuration and a set of sizing variables active under that configuration. A multidisciplinary analysis of this design returns a completion status and a set of observed responses. The available responses determine how the analysis updates the performance and risk models.

随后用数学符号区分完成事件、目标可得性与约束可判定性。实际的完成概率、过程约束通过概率和全部工程可行性按各自定义展开。

## 文献怎样支撑论证

- 以确认稿的 11 篇文献为起点，沿 [文献线索](07_References.md) 检索并回到原论文。兼顾经典工作和近三至五年的研究。参考导师对整稿约 20–30 篇以上高质量来源的建议，按问题补充证据。开篇可选 1–2 篇直接相关的航空综述，搭配有定量结论的原始研究。覆盖不同团队，兼顾 Morlier 团队等在混合变量、层级核和航空优化方面的工作。优先使用正式发表版本。
- 扩展重点随研究问题分配。混合变量进化搜索与 BO 用于交代预算动机，层级核和潜空间用于交代共享基础，部分观测与风险建模需要更充分的比较。对关键方向可先精读 3–5 篇代表作。每项局限紧贴被评述的方法、数据条件和原始出处。将本文的推论和文献作者实测的结论分开。
- 一段若重点介绍四项有可比数据的实证研究，争取让其中三项有可追溯的数字。交代任务、预算或样本规模、比较基准、指标及结果。优先采用相对变化或归一化量，区分百分比和百分点。仅报告原文支持的精度。理论工作以适用条件和结论为核心。跨任务的数值限定在各自算例内，分别解释预测误差、评价次数、计算时间与设计性能。
- 对发动机算例的失败比例，核对原文中随机初始设计的分母、求解失败原因和适用范围。不能由此推定飞机设计总体或 X-57 的工程提前中止率。缺乏全文时，删去无法核实的数字并在核验表中标注。
- 从 *Structural and Multidisciplinary Optimization* 与 *AIAA Journal* 各选至少一篇可阅读全文的研究论文，比较引言如何引出问题、方法如何定义变量和承接图式。可从 [Tfaily 等的飞行器隐藏约束研究](https://doi.org/10.1007/s00158-024-03833-8) 和 [Kenway 与 Martins 的多点机翼优化研究](https://doi.org/10.2514/1.J054154) 入手，再补充近期同类论文。两刊供行文参考，本轮沿用作者要求的作者–年份引文，参考文献按首次出现顺序去重并附 DOI 或原文链接。

## 方法论如何展开

每节先交代工程问题与本节要估计的量，再说明观测、假设、数学关系和预测用途。用上一节的输出引出下一节的输入。关键公式单独成行、连续编号，首次出现时定义符号、事件、尺度与优化方向，公式后解释工程含义。正文逐一引用图表，图注交代信息流和适用条件。

| 节 | 要回答的问题 | 与后续决策的联系 |
|---|---|---|
| 章首 | 给定构型和有效参数，预算内的最优可行设计如何定义？每次分析能返回哪些量？ | 用一张框架图与一张观测用途表说明记录如何进入模型。 |
| 2.1 性能感知潜空间贝叶斯优化基础框架 | 激活掩码、VAE、性能辅助监督与联合空间 GP 分别起什么作用？ | 明确哪些有效目标观测用于监督与预测。性能预测头辅助表示学习。核验 R9 的零均值目标 GP。交代 S-LSBO 继承关系与已公开方法依据。 |
| 2.2 基于部分观测的约束风险建模 | 在什么条件下，已观测量能给出约束终值下界？完整记录怎样帮助估计剩余增量及不确定性？ | 推导下界与代理估计之间的关系。区分已经确认越限和仍待判定的情形。 |
| 2.3 基于层级核的跨构型风险信息共享 | 共享项、构型族项和分支项对应什么相关性？ | 在 GP 后验中指出一条已知约束记录通过哪个协方差项影响另一构型，并解释如何保留分支差异。 |
| 2.4 性能–风险双代理架构 | 如何综合过程约束观测和完成事件，估计完成概率及约束满足概率？ | 解释误差赋权、对数几率融合、条件通过概率和修正关系。说明如何避免对中止风险重复加权。将两类预测与实际工程判定分开。 |
| 2.5 风险感知的潜空间贝叶斯优化流程 | 不同阶段如何分配下一次评价？ | 写清可行基准、目标样本支持、标准化改进排序、候选生成、局部搜索、解码筛选、反馈更新及预算。用一段可复现的伪代码连贯呈现。 |

第一项贡献对应 A1 的部分观测干预，第二项对应 A2 的跨构型风险共享干预。第三项为**性能–风险双代理架构**，统合前两项。正式 A3 保留风险训练与预测、常规工程约束及实际判定，移除过程风险对候选生成、局部搜索与最终选点的引导。A3 测试的是过程风险信息参与决策的作用。注意两案 A1 的历史版本差异。将序贯优化、通用 VAE 和 BO 流程列作方法基础。实验定义帮助核准贡献边界，具体种子、阈值与优劣留给后续章节。

## 英文写作与交付

- 直接以英语组织论证。句子的主语尽量是设计、观测、模型或明确的研究者，动词指向可辨识的过程。用肯定句说明模型使用哪些证据、适用范围及其后果。删除防御性自证、机械转折、反复否定、口号式创新宣告和无数据支持的褒义词。必要的数学限制、反例和不确定性须准确保留。
- 通读时单独连读每段末句与下段首句。读者应能看出下一段接住了什么问题。对符号、图、表、伪代码与段落间的因果关系再做一次检查。技术术语保持统一，避免逐段复述标题。
- 交付英文主稿和中文对照稿两份可编辑 Word。两版公式编号、图表、引文和论断强度一致。附独立核验表，逐条列出关键论断对应的来源、页码或表图位置、比较条件、必要的换算与代码位置。需要讨论的问题列在表末，正文保持连续。
- 首轮交付供作者共同审阅，实验和仓库保持原状。S-LSBO 在审稿与批注作为写作参考。按实际进度核实引用状态，技术结论回到原始论文和本研究代码核对。
