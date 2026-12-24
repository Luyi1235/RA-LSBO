# S-LSBO 在投期间的引用方案

[返回论文目录](README.md) · [方法论 §2.2](Methodology.md#sec22)

## 采用方案一，独立介绍 LSBO 基础架构

在 RA-LSBO 的方法论章节中增设“性能感知潜空间贝叶斯优化基础架构”一节。引用分子设计和结构化设计空间优化领域的代表性研究，分别说明潜空间表征学习、性能监督和潜空间贝叶斯优化的学术依据。在此基础上，精炼概括从 S-LSBO 沿用的 VAE、性能预测头和 BO 框架，交代其在飞行器层级混合变量设计中的具体实现，以及本研究对性能代理建模所作的调整。

这一安排使读者无需取得在投稿件便能理解并复现基础方法，同时明确两篇论文之间的继承关系。RA-LSBO 重点研究**飞行器多学科优化过程中不完整评价信息的有效利用及风险感知优化机制的构建**。待 S-LSBO 获得正式接收后，核对接收版本并补充必要的正式引用。当前方案不依赖公开预印本。

## 文献与论点的对应关系

| 文献 | 放在何处 | 可支持的论述 | 写作边界 |
| --- | --- | --- | --- |
| Gómez-Bombarelli 等（2018）[1] | §2.2 表征与性能监督 | 在分子设计中联合训练编码器、解码器与性质预测器，使连续表征包含与目标性质有关的信息。 | 用于说明性能辅助监督的依据。飞行器构型掩码和具体网络结构需自行定义。 |
| Tripp 等（2020）[2] | §2.2 表征更新 | 优化中获得的目标反馈可用于更新生成模型，使表征更有利于后续搜索。 | 原文采用按目标值加权的再训练。R9 采用辅助预测损失，不将二者写成同一训练规则。 |
| Maus 等（2022）[3] | §2.2 潜空间 BO | 结构化离散输入的潜空间表征可与贝叶斯优化相结合，表征与搜索方式之间的关系值得单独说明。 | 原文为 LOL-BO。R9 的代理模型和候选生成过程按本研究实现描述。 |

三篇文献分别支撑上述一般性方法。S-LSBO 与 RA-LSBO 之间直接的技术继承关系仍须单独说明。有关部分观测、约束贝叶斯优化和风险建模的研究另在相关工作及 §2.3–2.5 中引用。

## 可用于方法论开头的文字

> 结构化设计空间中的潜空间优化需要兼顾设计的可重构性和表征对性能差异的辨识能力。Gómez-Bombarelli 等（2018）在分子设计中将性质预测与生成模型联合训练。Tripp 等（2020）进一步利用优化过程中获得的性能反馈更新潜空间表征。Maus 等（2022）研究了结构化输入下潜空间表征与局部贝叶斯优化的协同设计。本文沿用作者前期 S-LSBO 研究（稿件在审）中的结构化编码、性能辅助监督与贝叶斯优化框架。下文给出本研究所采用的具体表征与代理模型，并进一步讨论当多学科评价提前终止、最终性能不可得时，如何利用已观测到的工程信息。

正式投稿前按实际稿件状态、目标期刊的匿名评审要求和引用格式调整括注。避免照搬前稿段落、公式编号或图件。

## 投稿与修回时的处理

- **仍在审。** 按 [SMO 投稿指南](https://link.springer.com/journal/158/submission-guidelines) 的 References、Additional Information References 和 Role of the Corresponding Author 条款，在正文说明未发表工作。正式参考文献表只列已发表或已接收且直接相关的工作。在投稿信中说明两篇稿件的关系、共用内容和新增贡献，如有共用数据或图件则逐项说明。
- **已接收或已发表。** 用接收版或出版版核实方法差异，在 §2.2 首次介绍继承关系处加入正式引用，并更新参考文献和投稿信。保留读者复现所需的架构说明。
- **如后续公开预印本。** [Springer Nature 预印本政策](https://support.springernature.com/en/support/solutions/articles/6000258807-preprints)允许审稿期间公开预印本。是否列入文后参考文献另按目标期刊当时的规则核对。

## 基础文献

1. Gómez-Bombarelli R et al. (2018) [Automatic Chemical Design Using a Data-Driven Continuous Representation of Molecules](https://doi.org/10.1021/acscentsci.7b00572). *ACS Central Science*, 4(2), 268–276.
2. Tripp A, Daxberger E, Hernández-Lobato JM (2020) [Sample-Efficient Optimization in the Latent Space of Deep Generative Models via Weighted Retraining](https://proceedings.neurips.cc/paper/2020/hash/81e3225c6ad49623167a4309eb4b2e75-Abstract.html). *NeurIPS 33*.
3. Maus N, Jones H, Moore J, Kusner MJ, Bradshaw J, Gardner J (2022) [Local Latent Space Bayesian Optimization over Structured Inputs](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ded98d28f82342a39f371c013dfb3058-Abstract-Conference.html). *NeurIPS 35*.
