# RA-LSBO · 风险感知潜空间贝叶斯优化

[论文工作区](../README.md) · [论文框架](../02_Paper_Outline.md) · [第 1 章引言](Introduction.md) · [写作交接](../Handover.md)

**2026-12-29 · 第 2 章章首及 §2.1 定稿**　英文主稿与中文译稿共用公式（1）至（10）和图 1 的编号。 [中英文 Word 版](RA-LSBO-Methodology-2.1.3.docx)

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

#### 2.1.2 Performance-Aware Latent-Space Learning

Configuration reconstruction encourages the VAE to retain the structural information of discrete configurations. For optimization, the latent representation should also reflect differences in aircraft performance across configurations. In molecular design, Gómez-Bombarelli et al. (2018) incorporated property prediction into autoencoder training to learn continuous representations associated with molecular properties. Following a similar principle, RA-LSBO incorporates aircraft performance prediction into VAE training to guide the learning of latent configuration representations.

Aircraft designs sharing the same discrete configuration may exhibit different performance characteristics as their continuous design variables vary. To account for these variations, the performance-prediction head takes the joint representation defined in Eq. (4) as its input. Let $\mathcal{D}_f$ denote the index set of evaluated designs with valid objective observations. The performance-prediction loss is defined as

```math
\mathcal{L}_{\mathrm{perf}}
=
\frac{1}{n_f}
\sum_{i\in\mathcal{D}_f}
\ell_{\mathrm{SL1}}
\left(
h_{\psi}(\boldsymbol{u}_i)
-\widetilde{f}_i
\right),
\tag{5}
```

where $n_f=|\mathcal{D}_f|$ is the number of valid objective observations, $\boldsymbol{u}_i$ is the joint representation of the $i$th design, $h_{\psi}$ denotes the performance-prediction head parameterized by $\psi$, and $\widetilde{f}_i$ is the standardized objective value. The smooth $L_1$ loss, denoted by $\ell_{\mathrm{SL1}}$, applies a quadratic penalty to small prediction errors and a linear penalty to large errors. Completed evaluations with valid objective values contribute to performance supervision even when the corresponding designs violate engineering constraints. Evaluations with missing objective values are excluded from Eq. (5).

To regularize the latent space, maximum mean discrepancy (MMD) is employed to match the aggregated posterior distribution to a standard normal prior (Tolstikhin et al. 2018). The aggregated posterior distribution over admissible discrete configurations is given by

```math
q_{\phi}(\boldsymbol{z})
=
\frac{1}{n_d}
\sum_{i=1}^{n_d}
q_{\phi}
\left(
\boldsymbol{z}\mid\boldsymbol{x}_{d,i}
\right),
\tag{6}
```

where $n_d$ is the number of admissible discrete configurations, and $\boldsymbol{x}_{d,i}$ denotes the $i$th discrete configuration. Matching the aggregated posterior to the prior regularizes the overall distribution of the latent representations while allowing individual configurations to retain distinct conditional distributions.

The configuration reconstruction loss, latent distribution regularization, and performance-prediction loss are combined into a joint training objective,

```math
\mathcal{L}_{\mathrm{rep}}
=
\mathcal{L}_{\mathrm{rec}}
+
\beta\operatorname{MMD}^{2}
\left(
q_{\phi}(\boldsymbol{z}),
\mathcal{N}(\boldsymbol{0},\boldsymbol{I}_r)
\right)
+
\mathcal{L}_{\mathrm{perf}},
\tag{7}
```

where $\mathcal{L}_{\mathrm{rec}}$ is the mean cross-entropy loss over the active discrete variables, $\beta$ controls the strength of latent distribution regularization, and $\boldsymbol{I}_r$ is the $r$-dimensional identity matrix. Prior to the activation of performance supervision, the training objective comprises the reconstruction loss and the latent distribution regularization term.

During joint training, performance-prediction errors are backpropagated through the prediction head to update the encoder and the learnable embeddings of nominal variables. As additional objective observations become available during optimization, the configuration representations are updated to reflect the observed performance responses. The resulting continuous–latent design space provides the input for subsequent performance surrogate modeling.

#### 2.1.3 Performance Surrogate in the Joint Design Space

The performance-prediction head introduced in Section 2.1.2 guides the learning of configuration representations. To assess the potential for performance improvement during Bayesian optimization, a GP surrogate is constructed in the joint design space to predict aircraft performance and quantify the associated uncertainty.

The GP is trained using all evaluated designs with valid objective observations. For the minimization problem defined in Eq. (1), the objective values are negated and standardized so that larger values indicate better performance. Let $y_i=(\bar{f}-f_i)/s_f$ denote the standardized performance of the $i$th design, where $\bar{f}$ and $s_f$ are the mean and standard deviation of the available objective values, respectively. Following Rasmussen and Williams (2006), a zero-mean GP with a Matérn $5/2$ covariance function is adopted:

```math
k_y(\bar{\boldsymbol{u}},\bar{\boldsymbol{u}}')
=
\left(1+\sqrt{5}\rho+\frac{5}{3}\rho^2\right)
\exp\left(-\sqrt{5}\rho\right),
\tag{8}
```

where $\bar{\boldsymbol{u}}$ and $\bar{\boldsymbol{u}}'$ are the normalized joint representations of two designs defined in Eq. (4), and $\rho=\|\bar{\boldsymbol{u}}-\bar{\boldsymbol{u}}'\|_2/\ell$ is their scaled Euclidean distance. The characteristic length scale $\ell$ is determined from the root-mean-square distance between two inputs independently drawn from the training set.

For designs sharing the same discrete configuration, the distance in Eq. (8) depends on the differences in their active continuous design variables. Across configurations, the activation masks and the learned configuration representations also contribute to this distance. The resulting covariance structure allows performance observations from related configurations to contribute to predictions for sparsely sampled configurations.

Given a candidate design with normalized joint representation $\bar{\boldsymbol{u}}_*$, the posterior mean of the performance GP is given by

```math
\mu_y(\bar{\boldsymbol{u}}_*)
=
\boldsymbol{k}_*^{\mathrm{T}}
\left(
\boldsymbol{K}_y+\sigma_{\varepsilon}^{2}\boldsymbol{I}_{n_f}
\right)^{-1}
\boldsymbol{y},
\tag{9}
```

where $\boldsymbol{y}\in\mathbb{R}^{n_f}$ is the vector of standardized performance observations, $\boldsymbol{K}_y\in\mathbb{R}^{n_f\times n_f}$ is the covariance matrix of the training inputs, and $\boldsymbol{k}_*\in\mathbb{R}^{n_f}$ contains the covariances between the candidate and the training inputs. The parameter $\sigma_{\varepsilon}^{2}$ denotes the observation noise variance, and $\boldsymbol{I}_{n_f}$ is the $n_f$-dimensional identity matrix. The corresponding posterior variance is

```math
\sigma_y^2(\bar{\boldsymbol{u}}_*)
=
k_y(\bar{\boldsymbol{u}}_*,\bar{\boldsymbol{u}}_*)
-
\boldsymbol{k}_*^{\mathrm{T}}
\left(
\boldsymbol{K}_y+\sigma_{\varepsilon}^{2}\boldsymbol{I}_{n_f}
\right)^{-1}
\boldsymbol{k}_*.
\tag{10}
```

The posterior mean and standard deviation characterize the predicted performance of a candidate design and the associated uncertainty, respectively. Both quantities are used to assess the potential for performance improvement during candidate selection. When a multidisciplinary evaluation terminates before the objective value becomes available, the resulting design lacks the performance observation required for GP training. However, the physical quantities recorded prior to termination may still provide information on the extent of constraint violation, which can be used to estimate the risk of constraint violation for other candidate designs.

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

#### 2.1.2 性能感知的潜空间学习

构型重构使 VAE 能够保留离散构型的结构信息。对于优化问题，潜空间表示还应反映不同构型之间的飞行器性能差异。在分子设计中，Gómez-Bombarelli 等（2018）将分子性质预测引入自编码器的训练过程，以学习与分子性质相关的连续表示。借鉴这一思想，RA-LSBO 在 VAE 训练过程中引入飞行器性能预测，以引导构型潜空间表示的学习。

具有相同离散构型的飞行器设计可能因连续设计变量取值的不同而表现出不同的性能特征。为考虑连续设计变量对飞行器性能的影响，性能预测头采用式（4）所定义的联合表示作为输入。令 $\mathcal{D}_f$ 表示具有有效目标观测值的已评价设计的索引集合，性能预测损失定义为

```math
\mathcal{L}_{\mathrm{perf}}
=
\frac{1}{n_f}
\sum_{i\in\mathcal{D}_f}
\ell_{\mathrm{SL1}}
\left(
h_{\psi}(\boldsymbol{u}_i)
-\widetilde{f}_i
\right),
\tag{5}
```

其中，$n_f=|\mathcal{D}_f|$ 表示有效目标观测值的数量，$\boldsymbol{u}_i$ 为第 $i$ 个设计的联合表示，$h_{\psi}$ 表示参数为 $\psi$ 的性能预测头，$\widetilde{f}_i$ 为标准化后的目标值。平滑 $L_1$ 损失函数 $\ell_{\mathrm{SL1}}$ 对较小的预测误差施加二次惩罚，对较大的预测误差施加线性惩罚。对于已完成评价且具有有效目标值的设计，即使其违反工程约束，相应的目标观测仍可用于性能监督。缺少目标值的评价样本不参与式（5）的计算。

为对潜空间进行正则化，采用最大均值差异（MMD）度量聚合后验分布与标准正态先验分布之间的差异（Tolstikhin 等，2018）。所有允许的离散构型所对应的聚合后验分布可表示为

```math
q_{\phi}(\boldsymbol{z})
=
\frac{1}{n_d}
\sum_{i=1}^{n_d}
q_{\phi}
\left(
\boldsymbol{z}\mid\boldsymbol{x}_{d,i}
\right),
\tag{6}
```

其中，$n_d$ 为允许的离散构型数量，$\boldsymbol{x}_{d,i}$ 表示第 $i$ 个离散构型。通过使聚合后验分布与先验分布相匹配，可以对潜空间表示的整体分布进行约束，同时允许不同构型保留各自的条件分布特征。

将构型重构损失、潜变量分布正则项与性能预测损失相结合，得到联合训练目标

```math
\mathcal{L}_{\mathrm{rep}}
=
\mathcal{L}_{\mathrm{rec}}
+
\beta\operatorname{MMD}^{2}
\left(
q_{\phi}(\boldsymbol{z}),
\mathcal{N}(\boldsymbol{0},\boldsymbol{I}_r)
\right)
+
\mathcal{L}_{\mathrm{perf}},
\tag{7}
```

其中，$\mathcal{L}_{\mathrm{rec}}$ 为有效离散变量上的平均交叉熵重构损失，$\beta$ 用于控制潜变量分布正则化的强度，$\boldsymbol{I}_r$ 为 $r$ 维单位矩阵。在启用性能监督之前，训练目标由重构损失与潜变量分布正则项组成。

在联合训练过程中，性能预测误差通过预测头反向传播，更新编码器及名义变量的可学习嵌入向量。随着优化过程中目标观测信息的不断积累，构型潜空间表示随之更新，以反映已有的性能响应特征。由此形成的连续变量与潜变量联合设计空间为后续性能代理建模提供输入。

#### 2.1.3 联合设计空间中的性能代理

第 2.1.2 节引入的性能预测头用于引导构型表示的学习。为评估贝叶斯优化过程中候选设计的性能改进潜力，在联合设计空间中建立 GP 代理模型，预测飞行器性能并量化相应的不确定性。

采用所有具有有效目标观测值的已评价设计训练 GP。对于式（1）所定义的最小化问题，将目标值取负并进行标准化，使较大的数值对应更优的性能。令 $y_i=(\bar{f}-f_i)/s_f$ 表示第 $i$ 个设计的标准化性能值，其中，$\bar{f}$ 和 $s_f$ 分别为已有有效目标观测值的均值和标准差。参照 Rasmussen 和 Williams（2006），采用零均值 GP，并选取 Matérn $5/2$ 协方差函数：

```math
k_y(\bar{\boldsymbol{u}},\bar{\boldsymbol{u}}')
=
\left(1+\sqrt{5}\rho+\frac{5}{3}\rho^2\right)
\exp\left(-\sqrt{5}\rho\right),
\tag{8}
```

其中，$\bar{\boldsymbol{u}}$ 和 $\bar{\boldsymbol{u}}'$ 分别为两个设计由式（4）定义的联合表示经过归一化后的向量，$\rho=\|\bar{\boldsymbol{u}}-\bar{\boldsymbol{u}}'\|_2/\ell$ 为两者之间的尺度化欧氏距离。特征长度尺度 $\ell$ 由训练集中独立抽取的两个输入向量之间距离的均方根确定。

对于具有相同离散构型的设计，式（8）中的距离取决于其有效连续设计变量的取值差异。对于不同构型的设计，变量激活掩码及学习得到的构型表示也会影响这一距离。由此建立的协方差关系使相关构型的性能观测能够用于样本稀缺构型的性能预测。

对于归一化联合表示为 $\bar{\boldsymbol{u}}_*$ 的候选设计，性能 GP 的后验均值为

```math
\mu_y(\bar{\boldsymbol{u}}_*)
=
\boldsymbol{k}_*^{\mathrm{T}}
\left(
\boldsymbol{K}_y+\sigma_{\varepsilon}^{2}\boldsymbol{I}_{n_f}
\right)^{-1}
\boldsymbol{y},
\tag{9}
```

其中，$\boldsymbol{y}\in\mathbb{R}^{n_f}$ 为标准化性能观测值向量，$\boldsymbol{K}_y\in\mathbb{R}^{n_f\times n_f}$ 为训练样本的协方差矩阵，$\boldsymbol{k}_*\in\mathbb{R}^{n_f}$ 为候选设计与各训练样本之间的协方差向量，$\sigma_{\varepsilon}^{2}$ 为观测噪声方差，$\boldsymbol{I}_{n_f}$ 为 $n_f$ 维单位矩阵。相应的后验方差为

```math
\sigma_y^2(\bar{\boldsymbol{u}}_*)
=
k_y(\bar{\boldsymbol{u}}_*,\bar{\boldsymbol{u}}_*)
-
\boldsymbol{k}_*^{\mathrm{T}}
\left(
\boldsymbol{K}_y+\sigma_{\varepsilon}^{2}\boldsymbol{I}_{n_f}
\right)^{-1}
\boldsymbol{k}_*.
\tag{10}
```

后验均值和标准差分别表征候选设计的预测性能及其不确定性，二者共同用于评估候选设计的性能改进潜力。当多学科评价在获得目标值之前中止时，相应设计缺少训练性能 GP 所需的性能观测。然而，评价中止前记录的物理量仍可能提供有关约束违反程度的信息，进而用于估计其他候选设计违反相应约束的风险。

---

## 参考文献

Kingma DP, Welling M (2014) Auto-Encoding Variational Bayes. *International Conference on Learning Representations (ICLR).*

Gómez-Bombarelli R et al. (2018) Automatic Chemical Design Using a Data-Driven Continuous Representation of Molecules. *ACS Central Science*, 4(2), 268–276.

Tolstikhin I, Bousquet O, Gelly S, Schölkopf B (2018) Wasserstein Auto-Encoders. *International Conference on Learning Representations (ICLR).*

Rasmussen CE, Williams CKI (2006) *Gaussian Processes for Machine Learning*. MIT Press, Cambridge, MA.
