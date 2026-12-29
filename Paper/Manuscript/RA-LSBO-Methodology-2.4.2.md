### 2.4.2 Adaptive Weighting for Predicting the Probability of Evaluation Completion

The probability of evaluation completion can be estimated from both the observed completion status of previously evaluated designs and the evolution of the physical quantities associated with process constraints. The former provides direct observations of whether an evaluation reaches its prescribed endpoint, whereas the latter provides quantitative information on the proximity of a candidate design to the termination threshold. RA-LSBO combines these two sources of information through an adaptive weighting scheme.

One approach to estimating the probability of evaluation completion is to construct a GP classification model using the observed completion status of previously evaluated designs. Completed and prematurely terminated evaluations are assigned binary labels of 1 and 0, respectively. The probability of evaluation completion, denoted by $p_R^{(C,0)}(\boldsymbol{x})$, is estimated using expectation propagation for approximate posterior inference (Nickisch and Rasmussen 2008).

The process constraint model provides an alternative estimate of the probability of evaluation completion. For the upper-bound constraint defined in Eq. (11), constraint satisfaction depends on the final value of the constrained physical quantity, whereas evaluation completion depends on whether the termination criterion is triggered before the prescribed endpoint. When early termination is governed by this constraint, the probability of evaluation completion defined in Eq. (24) can be expressed as

```math
p_R(\boldsymbol{x})
=
\Pr\left(
\sup_{\xi\in\Xi_{\mathrm{stop}}}
S(\xi,\boldsymbol{x})\leq B
\;\middle|\;
\boldsymbol{x},\mathcal{D}
\right),
\tag{25}
```

where $S(\xi,\boldsymbol{x})$ denotes the value of the constrained physical quantity for candidate design $\boldsymbol{x}$ at evaluation point $\xi$, and $\Xi_{\mathrm{stop}}$ represents the set of evaluation points at which the termination criterion applies. This set may consist of discrete points or a continuous interval.

For a monotonically accumulating physical quantity, the difference between its final value and the supremum in Eq. (25) represents the remaining net increase $T_{\mathrm{rem}}$. According to Eq. (11), the evaluation completion condition can be equivalently expressed as $g_j(\boldsymbol{x})\leq T_{\mathrm{rem}}$. RA-LSBO estimates the remaining net increase using its empirical mean $\overline{T}_{\mathrm{rem}}$ obtained from previously completed evaluations. Based on the posterior distribution of the constraint response, the probability of evaluation completion is estimated as

```math
p_R^{(E,0)}(\boldsymbol{x})
=
\Phi\left(
\frac{
\overline{T}_{\mathrm{rem}}
-\mu_{g_j}(\boldsymbol{x})
}{
\sigma_{g_j}(\boldsymbol{x})
}
\right),
\tag{26}
```

where $\mu_{g_j}(\boldsymbol{x})$ and $\sigma_{g_j}(\boldsymbol{x})$ are the posterior mean and standard deviation of the constraint response obtained from the risk surrogate described in Section 2.3. The superscripts $C$ and $E$ identify the estimates obtained from the classification model and the process constraint model, respectively, and the superscript $0$ indicates an uncalibrated estimate.

The GP classification model directly learns the relationship between the design variables and the evaluation completion event, whereas the process constraint model additionally exploits quantitative observations of the constrained physical quantity. The predictive accuracy of the former is influenced by the distribution of completed and prematurely terminated evaluations in the design space. The accuracy of the latter depends on both the prediction of the constraint response and the estimation of the remaining net increase. As observations accumulate and the regions explored during optimization change, the relative predictive accuracy of the two models may also vary.

To account for these variations, RA-LSBO adaptively determines the relative contributions of the two models based on their historical prediction errors. The two probability estimates are first calibrated by adjusting their intercepts on the log-odds scale using the available evaluation records. Let $p_R^{(C)}(\boldsymbol{x})$ and $p_R^{(E)}(\boldsymbol{x})$ denote the corresponding calibrated estimates. The weight assigned to the classification model is determined by the difference between the cumulative squared prediction errors of the two models,

```math
w_R=
\operatorname{sigmoid}\left\{
\sum_{i\in\mathcal{I}_R}
\left[
\left(p_{R,i}^{(E)}-r_i\right)^2
-
\left(p_{R,i}^{(C)}-r_i\right)^2
\right]
\right\},
\tag{27}
```

where $\mathcal{I}_R$ denotes the index set of previously evaluated designs for which both probability predictions are available, $p_{R,i}^{(E)}$ and $p_{R,i}^{(C)}$ are the probabilities predicted by the two models before evaluating the $i$th design, and $r_i$ is the observed completion indicator. The sigmoid function is defined as $\operatorname{sigmoid}(t)=[1+\exp(-t)]^{-1}$.

When no paired prediction records are available or the two models have equal cumulative prediction errors, Eq. (27) assigns equal weights to the two estimates. Upon obtaining a new evaluation result, the probabilities predicted before the evaluation are compared with the observed completion status. A smaller prediction error for the classification model increases its weight, whereas a smaller prediction error for the process constraint model increases the weight assigned to the latter.

Following the logarithmic opinion pooling approach (Heskes 1997), the two estimates of the same completion event are combined on the log-odds scale. The resulting probability of evaluation completion is given by

```math
\begin{aligned}
p_R^{*}(\boldsymbol{x})
=\operatorname{sigmoid}\big[
&(1-w_R)\operatorname{logit}
p_R^{(E)}(\boldsymbol{x})\\
&+w_R\operatorname{logit}
p_R^{(C)}(\boldsymbol{x})
\big],
\end{aligned}
\tag{28}
```

where $\operatorname{logit}(p)=\ln[p/(1-p)]$.

Through adaptive weighting, the risk surrogate exploits both the observed completion status and quantitative process constraint information while accounting for changes in their relative predictive accuracy during optimization. The resulting completion probability $p_R^{*}(\boldsymbol{x})$ is subsequently used to correct the probability of process constraint satisfaction.

---

### 2.4.2 评价完成概率的自适应加权预测

评价完成概率既可根据已有设计的评价完成状态进行估计，也可根据过程约束所对应物理量的演化规律进行估计。前者直接提供评价是否到达预定终点的观测信息，后者则提供候选设计与评价中止阈值之间距离的定量信息。RA-LSBO 通过自适应加权的方式综合利用这两类信息。

估计评价完成概率的一种方法是利用已有设计的评价完成状态构建 GP 分类模型，将评价完成与评价提前中止分别赋予二元标签 1 和 0。采用期望传播算法进行近似后验推断（Nickisch 和 Rasmussen，2008），得到候选设计的评价完成概率 $p_R^{(C,0)}(\boldsymbol{x})$。

过程约束模型提供了另一种评价完成概率的估计方式。对于式（11）所定义的上限约束，约束满足情况取决于受约束物理量的终值，而评价能否完成则取决于该物理量在到达预定评价终点之前是否触发中止条件。当评价中止由该约束决定时，式（24）所定义的评价完成概率可表示为

```math
p_R(\boldsymbol{x})
=
\Pr\left(
\sup_{\xi\in\Xi_{\mathrm{stop}}}
S(\xi,\boldsymbol{x})\leq B
\;\middle|\;
\boldsymbol{x},\mathcal{D}
\right),
\tag{25}
```

其中，$S(\xi,\boldsymbol{x})$ 表示候选设计 $\boldsymbol{x}$ 在评价位置 $\xi$ 处的受约束物理量，$\Xi_{\mathrm{stop}}$ 表示适用评价中止判据的位置集合，该集合可以由若干离散位置组成，也可以是连续区间。

对于在评价过程中单调累积的物理量，其终值与式（25）中上确界之差表示该物理量的剩余净增量 $T_{\mathrm{rem}}$。根据式（11），评价完成条件可等价表示为 $g_j(\boldsymbol{x})\leq T_{\mathrm{rem}}$。RA-LSBO 利用已有完整评价中剩余净增量的经验均值 $\overline{T}_{\mathrm{rem}}$ 对其进行估计。结合约束响应的后验分布，评价完成概率估计为

```math
p_R^{(E,0)}(\boldsymbol{x})
=
\Phi\left(
\frac{
\overline{T}_{\mathrm{rem}}
-\mu_{g_j}(\boldsymbol{x})
}{
\sigma_{g_j}(\boldsymbol{x})
}
\right),
\tag{26}
```

其中，$\mu_{g_j}(\boldsymbol{x})$ 和 $\sigma_{g_j}(\boldsymbol{x})$ 分别为第 2.3 节所述风险代理模型预测得到的约束响应后验均值和标准差。上标 $C$ 和 $E$ 分别表示由分类模型和过程约束模型得到的估计结果，上标 $0$ 表示未经校准的估计值。

GP 分类模型直接学习设计变量与评价完成事件之间的映射关系，而过程约束模型能够进一步利用受约束物理量的定量观测信息。前者的预测精度受到评价完成与评价中止样本在设计空间中分布情况的影响，后者则受到约束响应预测精度及剩余净增量估计误差的影响。随着优化过程中观测样本的积累及搜索区域的变化，两种模型的相对预测精度也可能发生改变。

为考虑上述变化，RA-LSBO 根据两种模型的历史预测误差自适应地确定各自的权重。利用已有评价记录，在对数几率尺度上对两种概率估计的截距进行校准。令 $p_R^{(C)}(\boldsymbol{x})$ 和 $p_R^{(E)}(\boldsymbol{x})$ 分别表示校准后的概率估计值，根据两种模型的累积平方预测误差之差确定分类模型的权重，

```math
w_R=
\operatorname{sigmoid}\left\{
\sum_{i\in\mathcal{I}_R}
\left[
\left(p_{R,i}^{(E)}-r_i\right)^2
-
\left(p_{R,i}^{(C)}-r_i\right)^2
\right]
\right\},
\tag{27}
```

其中，$\mathcal{I}_R$ 表示同时具有两种概率预测记录的已评价设计的索引集合，$p_{R,i}^{(E)}$ 和 $p_{R,i}^{(C)}$ 分别表示在第 $i$ 个设计接受评价之前由两种模型给出的评价完成概率，$r_i$ 为实际观测到的评价完成指示变量。Sigmoid 函数定义为 $\operatorname{sigmoid}(t)=[1+\exp(-t)]^{-1}$。

当尚无成对的历史预测记录或两种模型的累积预测误差相同时，式（27）赋予两种概率估计相同的权重。每次获得新的评价结果后，将两种模型在评价之前给出的完成概率与实际评价完成状态进行比较。当分类模型的预测误差较小时，其权重相应增大，反之则增大过程约束模型的权重。

参照对数意见池方法（Heskes，1997），在对数几率空间中对同一评价完成事件的两种概率估计进行加权，得到最终的评价完成概率预测值，

```math
\begin{aligned}
p_R^{*}(\boldsymbol{x})
=\operatorname{sigmoid}\big[
&(1-w_R)\operatorname{logit}
p_R^{(E)}(\boldsymbol{x})\\
&+w_R\operatorname{logit}
p_R^{(C)}(\boldsymbol{x})
\big],
\end{aligned}
\tag{28}
```

其中，$\operatorname{logit}(p)=\ln[p/(1-p)]$。

通过上述自适应加权方法，风险代理能够在综合利用评价完成状态及过程约束定量观测信息的同时，考虑两种信息来源在优化过程中相对预测精度的变化。由此得到的评价完成概率 $p_R^{*}(\boldsymbol{x})$ 将进一步用于修正过程约束满足概率。

---

### 本节新增参考文献

1. Nickisch H, Rasmussen CE (2008). Approximations for Binary Gaussian Process Classification. *Journal of Machine Learning Research*, 9, 2035–2078.
2. Heskes T (1997). Selecting Weighting Factors in Logarithmic Opinion Pools. *Advances in Neural Information Processing Systems*, 10.
