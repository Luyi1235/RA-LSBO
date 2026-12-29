### 2.3.2 Cross-Configuration Information Sharing and Risk Prediction

The hierarchical kernel introduced in Section 2.3.1 establishes the covariance relationships among candidate designs from different configuration branches. These relationships allow constraint observations obtained from one configuration to contribute to the prediction of constraint responses for other related configurations through GP regression.

Let $\boldsymbol{y}_{g_j}\in\mathbb{R}^{n_j}$ denote the vector of regression targets for the $j$th constraint collected across all configuration branches. Each entry corresponds to either an observed final constraint value from a complete evaluation or an estimated final constraint value obtained from Eq. (15). Combining the hierarchical kernel in Eq. (19) with the observation noise covariance matrix in Eq. (17), the GP regression coefficients are given by

```math
\boldsymbol{\alpha}_j
=
\left(
\boldsymbol{K}_{g_j}
+
\boldsymbol{\Sigma}_j
\right)^{-1}
\boldsymbol{y}_{g_j},
\tag{21}
```

where $\boldsymbol{K}_{g_j}\in\mathbb{R}^{n_j\times n_j}$ is the covariance matrix with entries $k_{g_j}(\boldsymbol{x}_i,\boldsymbol{x}_r)$, and $\boldsymbol{\alpha}_j\in\mathbb{R}^{n_j}$ contains the regression coefficients associated with the available constraint observations.

For a candidate design $\boldsymbol{x}_*$ belonging to configuration family $a_*$ and configuration branch $b_*$, substituting Eq. (19) into the posterior mean expression in Eq. (9) yields

```math
\begin{aligned}
\mu_{g_j}(\boldsymbol{x}_*)
={}&
w_{\mathrm{s}}
\sum_{i=1}^{n_j}
\alpha_{j,i}
k_{\mathrm{s}}(\boldsymbol{x}_*,\boldsymbol{x}_i)
\\
&+
w_{\mathrm{f}}
\sum_{i:\,a_i=a_*}
\alpha_{j,i}
+
w_{\mathrm{b}}
\sum_{i:\,b_i=b_*}
\alpha_{j,i},
\end{aligned}
\tag{22}
```

where $\alpha_{j,i}$ is the $i$th element of $\boldsymbol{\alpha}_j$, and $a_i$ and $b_i$ denote the configuration family and branch of the $i$th evaluated design, respectively.

The first term in Eq. (22) incorporates observations from all configuration branches according to their similarity to the candidate design. The second term provides a common adjustment to the predicted constraint responses within the same configuration family, while the third term accounts for deviations specific to the candidate branch. When a configuration branch has yet to be sampled, the third term vanishes, and its constraint response can be predicted using observations from other branches. As observations accumulate within the candidate branch, the branch-specific contribution allows the predicted feasibility boundary to reflect the constraint characteristics of that branch.

Cross-configuration information sharing also affects the uncertainty of constraint predictions. To examine the contribution of an individual observation, let $C_{j,-i}(\boldsymbol{x},\boldsymbol{x}')$ denote the posterior covariance of the $j$th constraint response conditioned on all available observations except the $i$th observation. With the surrogate model parameters and the remaining observations held fixed, incorporating the $i$th observation yields the posterior variance at $\boldsymbol{x}_*$ through Gaussian conditioning,

```math
\sigma_{g_j}^{2}(\boldsymbol{x}_*)
=
C_{j,-i}(\boldsymbol{x}_*,\boldsymbol{x}_*)
-
\frac{
C_{j,-i}^{2}(\boldsymbol{x}_*,\boldsymbol{x}_i)
}{
C_{j,-i}(\boldsymbol{x}_i,\boldsymbol{x}_i)
+
\sigma_{\varepsilon,j}^{2}
+
v_i
},
\tag{23}
```

where $C_{j,-i}(\boldsymbol{x}_*,\boldsymbol{x}_*)$ is the predictive variance before incorporating the $i$th observation, and $C_{j,-i}(\boldsymbol{x}_*,\boldsymbol{x}_i)$ characterizes the conditional covariance between the constraint responses of the candidate and the evaluated design. The additional observation variance $v_i$ is determined from Eq. (16).

The second term in Eq. (23) represents the reduction in predictive variance attributable to the $i$th observation. An observation from another configuration can reduce the predictive uncertainty of the candidate design when their constraint responses remain correlated after conditioning on the other observations. For a given conditional covariance structure, a larger uncertainty in the estimated final constraint value reduces the contribution of the corresponding partial observation.

The posterior mean obtained from Eq. (22) and the square root of the posterior variance obtained from Eq. (23) are used in Eq. (18) to estimate the probability of constraint satisfaction. Through the hierarchical kernel, RA-LSBO shares constraint information across related configurations while preserving configuration-specific differences in constraint responses. The observation variance introduced in Section 2.2 further accounts for the uncertainty associated with partial observations during information sharing. Even when few or no observations of a given constraint are available for a candidate configuration, RA-LSBO can draw on both complete and partial observations from related configurations to predict the risk of constraint violation.

---

### 2.3.2 跨构型信息共享与风险预测

第 2.3.1 节构建的层级核函数建立了不同构型分支下候选设计之间的协方差关系。通过 GP 回归，某一构型获得的约束观测信息可借助这种协方差关系参与其他相关构型的约束响应预测。

令 $\boldsymbol{y}_{g_j}\in\mathbb{R}^{n_j}$ 表示所有构型分支上第 $j$ 个约束的回归目标向量，其中各元素分别对应完整评价中实际观测到的约束终值或由式（15）估计得到的约束终值。结合式（19）中的层级核函数与式（17）中的观测噪声协方差矩阵，GP 回归系数表示为

```math
\boldsymbol{\alpha}_j
=
\left(
\boldsymbol{K}_{g_j}
+
\boldsymbol{\Sigma}_j
\right)^{-1}
\boldsymbol{y}_{g_j},
\tag{21}
```

其中，$\boldsymbol{K}_{g_j}\in\mathbb{R}^{n_j\times n_j}$ 为协方差矩阵，其第 $i$ 行、第 $r$ 列的元素为 $k_{g_j}(\boldsymbol{x}_i,\boldsymbol{x}_r)$，$\boldsymbol{\alpha}_j\in\mathbb{R}^{n_j}$ 为各约束观测所对应的回归系数向量。

对于属于构型族 $a_*$ 和构型分支 $b_*$ 的候选设计 $\boldsymbol{x}_*$，将式（19）代入式（9）中的后验均值表达式，可得

```math
\begin{aligned}
\mu_{g_j}(\boldsymbol{x}_*)
={}&
w_{\mathrm{s}}
\sum_{i=1}^{n_j}
\alpha_{j,i}
k_{\mathrm{s}}(\boldsymbol{x}_*,\boldsymbol{x}_i)
\\
&+
w_{\mathrm{f}}
\sum_{i:\,a_i=a_*}
\alpha_{j,i}
+
w_{\mathrm{b}}
\sum_{i:\,b_i=b_*}
\alpha_{j,i},
\end{aligned}
\tag{22}
```

其中，$\alpha_{j,i}$ 为 $\boldsymbol{\alpha}_j$ 的第 $i$ 个元素，$a_i$ 和 $b_i$ 分别表示第 $i$ 个已评价设计所属的构型族和构型分支。

式（22）中的第一项根据已评价设计与候选设计之间的相似性，综合利用所有构型分支的观测信息。第二项对同一构型族内的约束响应预测进行共同修正，第三项则进一步考虑候选构型分支特有的响应偏差。当某一构型分支尚无观测样本时，第三项为零，此时可以利用其他构型分支已有的观测信息预测该构型的约束响应。随着该构型分支内观测样本的积累，分支特有的协方差贡献使预测得到的可行边界能够反映该构型自身的约束响应特征。

跨构型信息共享还会影响约束预测的不确定性。为分析单个观测样本对预测不确定性的影响，令 $C_{j,-i}(\boldsymbol{x},\boldsymbol{x}')$ 表示在给定除第 $i$ 个观测样本以外的所有可用观测条件下，第 $j$ 个约束响应的后验协方差。在保持代理模型参数及其他观测信息不变的情况下，根据高斯条件分布，引入第 $i$ 个观测样本后，候选设计 $\boldsymbol{x}_*$ 处的后验方差为

```math
\sigma_{g_j}^{2}(\boldsymbol{x}_*)
=
C_{j,-i}(\boldsymbol{x}_*,\boldsymbol{x}_*)
-
\frac{
C_{j,-i}^{2}(\boldsymbol{x}_*,\boldsymbol{x}_i)
}{
C_{j,-i}(\boldsymbol{x}_i,\boldsymbol{x}_i)
+
\sigma_{\varepsilon,j}^{2}
+
v_i
},
\tag{23}
```

其中，$C_{j,-i}(\boldsymbol{x}_*,\boldsymbol{x}_*)$ 为引入第 $i$ 个观测样本之前的预测方差，$C_{j,-i}(\boldsymbol{x}_*,\boldsymbol{x}_i)$ 表征候选设计与已评价设计的约束响应之间的条件协方差。附加观测方差 $v_i$ 由式（16）确定。

式（23）中的第二项表示第 $i$ 个观测样本所带来的预测方差减小量。当给定其他观测信息后，两个设计的约束响应仍具有相关性时，来自其他构型的观测信息可以降低当前候选设计的预测不确定性。在给定条件协方差结构的情况下，估计得到的约束终值所具有的不确定性越大，相应部分观测对降低预测不确定性的贡献越小。

将式（22）所得的后验均值与式（23）所得后验方差的平方根代入式（18），即可估计候选设计的约束满足概率。RA-LSBO 通过层级核函数在相关构型之间共享约束信息，同时保留各构型特有的约束响应差异。第 2.2 节引入的观测方差进一步使信息共享过程考虑了部分观测所具有的不确定性。由此，即使某一候选构型仅具有少量相应约束的观测样本，甚至尚未获得该约束的观测信息，RA-LSBO 仍可综合利用相关构型的完整观测与部分观测，预测候选设计违反该约束的风险。
