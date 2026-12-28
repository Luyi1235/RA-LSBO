# RA-LSBO · 风险感知潜空间贝叶斯优化

[论文工作区](../README.md) · [论文框架](../02_Paper_Outline.md) · [第 1 章引言](Introduction.md) · [写作交接](../Handover.md)

**2026-12-28 · 第 2 章章首定稿**　英文主稿与中文译稿共用公式（1）和图 1 的编号。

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
