# RA-LSBO · 风险感知潜空间贝叶斯优化

[论文工作区](../README.md) · [论文框架](../02_Paper_Outline.md) · [第 1 章引言](Introduction.md) · [写作交接](../Handover.md)

**2026-12-28 · 第 2 章章首及 §2.1.1 定稿**　英文主稿与中文译稿共用公式（1）至（4）和图 1 的编号。 [中英文 Word 版](RA-LSBO-Methodology-2.1.1.docx)

## 2 Risk-Aware Latent-Space Bayesian Optimization

In aircraft conceptual design, the activation and admissible ranges of continuous design variables may depend on discrete configuration choices, giving rise to a hierarchical mixed-variable design space. The joint optimization of discrete configurations and continuous design variables can be formulated as

```math
\left\{
\begin{aligned}
\text{minimize}\quad
& f(\boldsymbol{x}_c,\boldsymbol{x}_d)\\[5pt]
\text{with respect to}\quad
& \boldsymbol{x}_c\in\Omega_c(\boldsymbol{x}_d),\quad
\boldsymbol{x}_d\in\Omega_d\\[5pt]
\text{subject to}\quad
& g_j(\boldsymbol{x}_c,\boldsymbol{x}_d)\leq 0,\quad
j=1,\ldots,n_g,
\end{aligned}
\right.
\tag{1}
```

where $\boldsymbol{x}_c$ and $\boldsymbol{x}_d$ denote the continuous design-variable vector and the discrete configuration vector, respectively, $\Omega_d$ is the discrete configuration space, and $\Omega_c(\boldsymbol{x}_d)$ specifies the admissible domain of the active continuous design variables under configuration $\boldsymbol{x}_d$. The objective function $f$ characterizes the aircraft performance of interest, $g_j$ denotes the $j$th engineering constraint, and $n_g$ is the number of constraints.

During a multidisciplinary evaluation, the objective and constraint values may become available at different stages of the analysis. Early termination may therefore result in partial observations of the design responses. For certain engineering constraints, observations obtained before termination can establish whether a constraint has been violated and provide quantitative information about the extent of the violation, even when the objective value remains unavailable. A completed evaluation may also yield a valid objective value for a design that violates one or more engineering constraints. These differences in the availability of objective and constraint information motivate the development of a performance–risk dual-surrogate architecture.

Figure 1 illustrates the overall framework of RA-LSBO. The performance surrogate uses available objective values to predict the performance of candidate designs and quantify the associated uncertainty. The risk surrogate incorporates evaluation completion records and available constraint observations to estimate the probabilities of evaluation completion and constraint satisfaction. The acquisition function combines these predictions to balance potential performance improvement against the likelihood of obtaining a feasible design. To facilitate information sharing across related configurations, RA-LSBO combines a performance-aware latent representation of discrete configurations with their active continuous design variables.

**[Insert Fig. 1 here]**

**Fig. 1** Overall framework of RA-LSBO for hierarchical mixed-variable aircraft design under partial observations

### 2.1 Performance-Aware Latent-Space Bayesian Optimization Framework

#### 2.1.1 Joint Representation of Hierarchical Mixed Variables

Aircraft configurations may share certain design variables while differing in the activation of others. For example, the wing span is a common design variable across different propulsion layouts, whereas the number and diameter of high-lift propellers are relevant only to configurations equipped with such propellers. Surrogate modeling across configurations therefore requires a representation that accounts for both the relationships among discrete configuration choices and the conditional activation of design variables. Following the structured representation developed in S-LSBO, RA-LSBO employs a variational autoencoder (VAE) to encode discrete configurations into a continuous latent space and combines the resulting representations with the active continuous design variables.

Discrete configuration variables are classified as ordinal or nominal according to their physical characteristics. Ordinal variables, such as the number of propulsors, have an intrinsic ordering that can be preserved through normalized level coordinates. Nominal variables, such as airfoil families and propulsion layouts, are represented by learnable embedding vectors that capture similarities among categories. To account for hierarchical dependencies, the embedding of each discrete variable is weighted by its activation mask,

```math
\widetilde{\boldsymbol{e}}_j
= m_{d,j}(\boldsymbol{x}_d)\boldsymbol{e}_j,
\tag{2}
```

where $\boldsymbol{e}_j$ is the embedding vector of the $j$th discrete variable, and $m_{d,j}(\boldsymbol{x}_d)\in\{0,1\}$ indicates whether the variable is active under configuration $\boldsymbol{x}_d$, taking a value of 1 for an active variable and 0 otherwise.

The masked embeddings are concatenated and passed to the VAE encoder. Following the variational formulation of Kingma and Welling (2014), the approximate posterior distribution of the configuration latent variable is parameterized as

```math
q_{\phi}(\boldsymbol{z}\mid\boldsymbol{x}_d)
= \mathcal{N}\!\left(
\boldsymbol{\mu}_{\phi}(\boldsymbol{x}_d),
\operatorname{diag}\!\left(
\boldsymbol{\sigma}_{\phi}^{2}(\boldsymbol{x}_d)
\right)
\right),
\tag{3}
```

where $\boldsymbol{z}\in\mathbb{R}^{r}$ is the configuration latent vector, $r$ is the latent dimension, and $\phi$ denotes the encoder parameters. The vectors $\boldsymbol{\mu}_{\phi}$ and $\boldsymbol{\sigma}_{\phi}^{2}$ contain the means and variances of the latent variables, respectively. The decoder reconstructs individual discrete variables through separate output heads, with the activation masks restricting the reconstruction loss to active variables.

For surrogate modeling, the posterior mean provides a deterministic representation of each discrete configuration. The joint representation of a candidate design is constructed as

```math
\boldsymbol{u}(\boldsymbol{x}_c,\boldsymbol{x}_d)
= \left[
\boldsymbol{m}_c(\boldsymbol{x}_d)
\odot\widetilde{\boldsymbol{x}}_c,\,
\boldsymbol{m}_c(\boldsymbol{x}_d),\,
\boldsymbol{\mu}_{\phi}(\boldsymbol{x}_d)
\right],
\tag{4}
```

where $\widetilde{\boldsymbol{x}}_c\in\mathbb{R}^{p}$ is the normalized continuous design-variable vector, $p$ is the total number of continuous design variables, $\boldsymbol{m}_c(\boldsymbol{x}_d)\in\{0,1\}^{p}$ is the corresponding activation mask, and $\odot$ denotes element-wise multiplication. Retaining the activation mask as a separate component distinguishes an inactive variable from an active variable whose normalized value is zero. The resulting representation places candidate designs from different configurations in a common space while preserving their configuration-dependent variable activation patterns.

---

## 2 风险感知潜空间贝叶斯优化

在飞行器概念设计中，连续设计变量的激活状态及其取值范围可能取决于离散构型的选择，由此形成层级混合变量设计空间。离散构型与连续设计变量的联合优化问题可表示为

```math
\left\{
\begin{aligned}
\text{minimize}\quad
& f(\boldsymbol{x}_c,\boldsymbol{x}_d)\\[5pt]
\text{with respect to}\quad
& \boldsymbol{x}_c\in\Omega_c(\boldsymbol{x}_d),\quad
\boldsymbol{x}_d\in\Omega_d\\[5pt]
\text{subject to}\quad
& g_j(\boldsymbol{x}_c,\boldsymbol{x}_d)\leq 0,\quad
j=1,\ldots,n_g,
\end{aligned}
\right.
\tag{1}
```

其中，$\boldsymbol{x}_c$ 和 $\boldsymbol{x}_d$ 分别表示连续设计变量向量和离散构型向量，$\Omega_d$ 为离散构型空间，$\Omega_c(\boldsymbol{x}_d)$ 为构型 $\boldsymbol{x}_d$ 下有效连续设计变量的允许取值域。目标函数 $f$ 表征所关注的飞行器性能，$g_j$ 表示第 $j$ 项工程约束，$n_g$ 为工程约束的数量。

在多学科评价过程中，目标值与各项约束值可能在不同的分析阶段获得。因此，评价提前中止可能导致设计响应仅被部分观测。对于某些工程约束，即使尚未获得目标值，仍可利用评价中止前获得的观测值判断相应约束是否已被违反，并进一步获取有关约束违反程度的定量信息。此外，评价顺利完成的设计也可能具有有效的目标值，但仍违反一项或多项工程约束。目标信息与约束信息在可得性上的差异，为构建性能–风险双代理架构提供了依据。

图1展示了 RA-LSBO 的总体框架。性能代理利用已有的目标值预测候选设计的性能，并量化相应的预测不确定性。风险代理综合评价完成记录及已有的约束观测，估计候选设计的评价完成概率与约束满足概率。采集函数综合两类代理的预测结果，权衡候选设计的性能改进潜力与获得可行设计的可能性。为促进相关构型之间的信息共享，RA-LSBO 将离散构型的性能感知潜空间表示与其有效连续设计变量相结合。

**【此处插入图1】**

**图1** 部分观测下飞行器层级混合变量设计的 RA-LSBO 总体框架

### 2.1 性能感知潜空间贝叶斯优化基础框架

#### 2.1.1 层级混合变量的联合表示

不同飞行器构型之间可能具有部分相同的设计变量，而其他设计变量的激活状态则随构型的选择而变化。例如，不同推进布局的飞行器均可将机翼翼展作为设计变量，而增升螺旋桨的数量与直径仅对配备增升螺旋桨的构型具有实际意义。因此，跨构型代理建模需要同时考虑离散构型选择之间的关联以及设计变量的条件激活关系。沿用 S-LSBO 中的结构化表示方法，RA-LSBO 采用变分自编码器（VAE）将离散构型编码至连续潜空间，并将所得的潜空间表示与有效连续设计变量相结合。

根据物理特征，离散构型变量可分为序数变量与名义变量。螺旋桨数量等序数变量具有固有的顺序关系，可通过归一化等级坐标保留其顺序信息。翼型类别、推进布局等名义变量则采用可学习的嵌入向量表示，以刻画不同类别之间的相似性。为考虑变量间的层级依赖关系，利用激活掩码对各离散变量的嵌入向量进行加权，

```math
\widetilde{\boldsymbol{e}}_j
= m_{d,j}(\boldsymbol{x}_d)\boldsymbol{e}_j,
\tag{2}
```

其中，$\boldsymbol{e}_j$ 表示第 $j$ 个离散变量的嵌入向量，$m_{d,j}(\boldsymbol{x}_d)\in\{0,1\}$ 表示该变量在构型 $\boldsymbol{x}_d$ 下的激活状态，变量激活时取1，否则取0。

将经过掩码处理的嵌入向量拼接后输入 VAE 编码器。根据 Kingma 和 Welling（2014）提出的变分推断框架，构型潜变量的近似后验分布可表示为

```math
q_{\phi}(\boldsymbol{z}\mid\boldsymbol{x}_d)
= \mathcal{N}\!\left(
\boldsymbol{\mu}_{\phi}(\boldsymbol{x}_d),
\operatorname{diag}\!\left(
\boldsymbol{\sigma}_{\phi}^{2}(\boldsymbol{x}_d)
\right)
\right),
\tag{3}
```

其中，$\boldsymbol{z}\in\mathbb{R}^{r}$ 表示构型潜变量向量，$r$ 为潜空间维数，$\phi$ 表示编码器参数，$\boldsymbol{\mu}_{\phi}$ 和 $\boldsymbol{\sigma}_{\phi}^{2}$ 分别表示潜变量的均值向量和方差向量。解码器通过独立的输出分支分别重构各离散变量，并利用激活掩码使重构损失仅作用于有效变量。

在代理建模过程中，采用潜变量的后验均值作为各离散构型的确定性表示。候选设计的联合表示可构建为

```math
\boldsymbol{u}(\boldsymbol{x}_c,\boldsymbol{x}_d)
= \left[
\boldsymbol{m}_c(\boldsymbol{x}_d)
\odot\widetilde{\boldsymbol{x}}_c,\,
\boldsymbol{m}_c(\boldsymbol{x}_d),\,
\boldsymbol{\mu}_{\phi}(\boldsymbol{x}_d)
\right],
\tag{4}
```

其中，$\widetilde{\boldsymbol{x}}_c\in\mathbb{R}^{p}$ 为归一化后的连续设计变量向量，$p$ 为连续设计变量的总数，$\boldsymbol{m}_c(\boldsymbol{x}_d)\in\{0,1\}^{p}$ 为对应的激活掩码，$\odot$ 表示逐元素乘积。将激活掩码作为独立分量保留，可以区分未激活的变量与已激活但归一化取值为零的变量。由此，不同构型下的候选设计能够在统一空间中进行表示，同时保留各构型对应的变量激活关系。

---

## 参考文献

Kingma DP, Welling M (2014) Auto-Encoding Variational Bayes. *International Conference on Learning Representations (ICLR).*
