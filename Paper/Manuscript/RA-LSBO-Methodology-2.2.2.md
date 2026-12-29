### 2.2.2 Risk Surrogate Modeling Based on Lower Bounds on Final Constraint Values

The lower bound derived in Eq. (13) provides quantitative information on the extent of constraint violation. Directly using this lower bound as the observed final constraint value in GP regression would implicitly assume that the remaining net change equals its physical lower bound, potentially underestimating the extent of constraint violation. To account for the unobserved portion of the evaluation, RA-LSBO estimates the remaining net change from completed evaluations and incorporates the uncertainty associated with this estimate into GP regression.

Let $\xi_i$ denote the point at which the evaluation of the $i$th design terminates, and let $\mathcal{C}_i$ denote the set of completed evaluations for which observations at the corresponding point are available. For each completed evaluation $r\in\mathcal{C}_i$, the remaining net change relative to $\xi_i$ is calculated as

```math
T_{ir}
=
S_{\mathrm{final},r}
-
S_r(\xi_i),
\tag{14}
```

where $S_{\mathrm{final},r}$ is the final value of the constrained physical quantity in the $r$th completed evaluation, and $S_r(\xi_i)$ is its observed value at the point corresponding to $\xi_i$.

The remaining net change of the interrupted evaluation is estimated using the empirical mean $\overline{T}_i=\frac{1}{n_i}\sum_{r\in\mathcal{C}_i}T_{ir}$, where $n_i=|\mathcal{C}_i|$ is the number of available completed evaluations. Combining Eqs. (12) and (13), the regression target for the $j$th constraint is constructed as

```math
\widehat{g}_{j,i}
=
\underline{g}_{j,i}
+
\left(
\overline{T}_i
-
\underline{T}_{\mathrm{rem},i}
\right),
\tag{15}
```

where $\underline{g}_{j,i}$ is the lower bound on the final constraint value of the $i$th design, and $\underline{T}_{\mathrm{rem},i}$ is the corresponding physical lower bound on the remaining net change. For a completed evaluation, the observed constraint value is used directly as the regression target.

The uncertainty associated with Eq. (15) depends on both the variability of the remaining net change across completed evaluations and the number of observations available for its estimation. To account for these two factors, an additional observation variance is assigned to each incomplete evaluation,

```math
v_i
=
\frac{1}{n_i}
\sum_{r\in\mathcal{C}_i}
\left(T_{ir}-\overline{T}_i\right)^2
+
\frac{1}{n_i^2}
\sum_{r\in\mathcal{C}_i}
T_{ir}^{\,2},
\tag{16}
```

where the first term represents the empirical variance of the remaining net change, and the second term introduces a finite-sample correction based on its second moment. For a given empirical second moment, the correction decreases with increasing sample size and retains a nonzero uncertainty contribution when only one completed evaluation with a nonzero remaining increment is available. For completed evaluations, $v_i$ is set to zero.

The observed and estimated constraint values are incorporated into a single GP surrogate with observation-dependent noise variances. The corresponding observation noise covariance matrix is expressed as

```math
\boldsymbol{\Sigma}_j
=
\sigma_{\varepsilon,j}^{2}
\boldsymbol{I}_{n_j}
+
\operatorname{diag}
\left(v_1,v_2,\ldots,v_{n_j}\right),
\tag{17}
```

where $n_j$ is the number of training samples available for the $j$th constraint, $\sigma_{\varepsilon,j}^{2}$ is the baseline observation noise variance, and $\boldsymbol{I}_{n_j}$ is the $n_j$-dimensional identity matrix.

Replacing the uniform observation noise covariance in Eqs. (9) and (10) with $\boldsymbol{\Sigma}_j$ allows the contribution of each training sample to the GP posterior to vary with the uncertainty of its constraint value. Partial observations associated with greater uncertainty exert less influence on the posterior prediction, while those with well-characterized remaining increments provide more informative estimates of the final constraint value.

For a candidate design $\boldsymbol{x}=(\boldsymbol{x}_c,\boldsymbol{x}_d)$, the probability of satisfying the $j$th constraint is initially estimated as

```math
p_j^{(0)}(\boldsymbol{x})
=
\Phi\left(
\frac{-\mu_{g_j}(\boldsymbol{x})}
{\sigma_{g_j}(\boldsymbol{x})}
\right),
\tag{18}
```

where $\mu_{g_j}(\boldsymbol{x})$ and $\sigma_{g_j}(\boldsymbol{x})$ are the posterior mean and standard deviation of the constraint GP, respectively, and $\Phi(\cdot)$ denotes the cumulative distribution function of the standard normal distribution.

By incorporating the estimated final constraint values and their associated uncertainties into GP regression, RA-LSBO integrates partial observations from terminated evaluations with the constraint values obtained from completed evaluations. For designs that violate the same constraint, differences in the observed extent of violation are reflected in the regression targets, while the observation variances account for the uncertainty introduced by the unobserved portion of each evaluation. This formulation allows evaluations terminated before the objective value becomes available to contribute to the prediction of constraint satisfaction probabilities for subsequent candidate designs.

---

### 2.2.2 基于约束终值下界的风险代理建模

式（13）所确定的约束终值下界提供了有关约束违反程度的定量信息。若直接将该下界作为实际观测到的约束终值用于 GP 回归，则相当于假设剩余净增量恰好取其物理下界，从而可能低估约束违反程度。为考虑评价过程中尚未观测到的部分，RA-LSBO 利用已有完整评价估计剩余净增量，并将该估计所具有的不确定性引入 GP 回归模型。

令 $\xi_i$ 表示第 $i$ 个设计的评价中止位置，$\mathcal{C}_i$ 表示能够获得对应评价位置处观测值的完整评价集合。对于每个完整评价 $r\in\mathcal{C}_i$，其相对于评价位置 $\xi_i$ 的剩余净增量为

```math
T_{ir}
=
S_{\mathrm{final},r}
-
S_r(\xi_i),
\tag{14}
```

其中，$S_{\mathrm{final},r}$ 为第 $r$ 个完整评价中受约束物理量的终值，$S_r(\xi_i)$ 为该物理量在与 $\xi_i$ 相对应的评价位置处的观测值。

采用经验均值 $\overline{T}_i=\frac{1}{n_i}\sum_{r\in\mathcal{C}_i}T_{ir}$ 估计中止评价的剩余净增量，其中，$n_i=|\mathcal{C}_i|$ 为可用的完整评价数量。结合式（12）和式（13），第 $j$ 个约束的回归目标值构建为

```math
\widehat{g}_{j,i}
=
\underline{g}_{j,i}
+
\left(
\overline{T}_i
-
\underline{T}_{\mathrm{rem},i}
\right),
\tag{15}
```

其中，$\underline{g}_{j,i}$ 为第 $i$ 个设计的约束终值下界，$\underline{T}_{\mathrm{rem},i}$ 为相应剩余净增量的物理下界。对于完整评价，直接采用实际观测到的约束值作为回归目标值。

式（15）所对应的不确定性取决于不同完整评价之间剩余净增量的变异程度以及可用于估计该增量的观测样本数量。为考虑这两方面因素，对每个不完整评价引入附加观测方差，

```math
v_i
=
\frac{1}{n_i}
\sum_{r\in\mathcal{C}_i}
\left(T_{ir}-\overline{T}_i\right)^2
+
\frac{1}{n_i^2}
\sum_{r\in\mathcal{C}_i}
T_{ir}^{\,2},
\tag{16}
```

其中，第一项表示剩余净增量的经验方差，第二项为基于其二阶矩引入的有限样本修正项。在经验二阶矩给定的情况下，该修正项随样本数量的增加而减小，并在仅有一个具有非零剩余净增量的完整评价时，仍能保留非零的不确定性贡献。对于完整评价，取 $v_i=0$。

将实际观测与估计得到的约束值纳入具有样本相关观测噪声方差的统一 GP 代理模型。相应的观测噪声协方差矩阵表示为

```math
\boldsymbol{\Sigma}_j
=
\sigma_{\varepsilon,j}^{2}
\boldsymbol{I}_{n_j}
+
\operatorname{diag}
\left(v_1,v_2,\ldots,v_{n_j}\right),
\tag{17}
```

其中，$n_j$ 为第 $j$ 个约束可用的训练样本数量，$\sigma_{\varepsilon,j}^{2}$ 为基础观测噪声方差，$\boldsymbol{I}_{n_j}$ 为 $n_j$ 维单位矩阵。

将式（9）和式（10）中的统一观测噪声协方差替换为 $\boldsymbol{\Sigma}_j$，使各训练样本对 GP 后验预测的影响随其约束值的不确定性而变化。不确定性较大的部分观测对后验预测的影响相对较小，而剩余净增量能够得到较准确估计的部分观测则可为约束终值预测提供更充分的信息。

对于候选设计 $\boldsymbol{x}=(\boldsymbol{x}_c,\boldsymbol{x}_d)$，其满足第 $j$ 个约束的概率初步估计为

```math
p_j^{(0)}(\boldsymbol{x})
=
\Phi\left(
\frac{-\mu_{g_j}(\boldsymbol{x})}
{\sigma_{g_j}(\boldsymbol{x})}
\right),
\tag{18}
```

其中，$\mu_{g_j}(\boldsymbol{x})$ 和 $\sigma_{g_j}(\boldsymbol{x})$ 分别为约束 GP 的后验均值和标准差，$\Phi(\cdot)$ 为标准正态分布的累积分布函数。

通过将估计得到的约束终值及其不确定性引入 GP 回归模型，RA-LSBO 将中止评价中的部分观测与完整评价获得的约束值纳入统一的代理模型。对于违反同一约束的设计，回归目标值反映了已观测到的约束违反程度的差异，观测方差则反映了评价过程中未观测部分所引入的不确定性。由此，即使评价在获得目标值之前中止，已有的部分观测仍可用于预测后续候选设计的约束满足概率。
