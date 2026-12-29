## 2.5 Risk-Aware Latent-Space Bayesian Optimization Procedure

### 2.5.1 Acquisition Strategy Combining Performance Potential and Feasibility

Under a limited evaluation budget, the selection of candidate designs depends on both their potential for performance improvement and their likelihood of satisfying the engineering constraints. During the early stages of optimization, partial observations may provide information on the feasibility of candidate designs before a feasible design has been identified. As feasible designs and valid objective observations accumulate, the performance surrogate can further guide the search toward designs with improved performance. RA-LSBO accordingly adopts a two-stage acquisition strategy that initially prioritizes the identification of feasible designs and subsequently incorporates the potential for performance improvement.

The feasibility of a candidate design is assessed using the corrected probability of process constraint satisfaction obtained from Eq. (32) and the predicted satisfaction probabilities of the remaining engineering constraints. Following the treatment of multiple constraints in constrained BO (Gardner et al. 2014), the joint probability of satisfying the remaining engineering constraints is approximated under the conditional independence assumption as

```math
p_{\mathrm{eng}}(\boldsymbol{x})
=
\prod_{j\in\mathcal{J}_{\mathrm{eng}}}
p_j(\boldsymbol{x}),
\tag{33}
```

where $\mathcal{J}_{\mathrm{eng}}$ denotes the index set of applicable engineering constraints excluding the process constraint, and $p_j(\boldsymbol{x})$ is the predicted probability of satisfying the $j$th constraint.

In aircraft design optimization, the optimal design may lie on the boundary of one or more engineering constraints (Jonsson et al. 2023). Directly weighting candidate designs by their predicted feasibility probabilities may favor designs located well within the feasible region, limiting the exploration of potentially competitive designs near constraint boundaries. Drawing on the concept of balanced exploration in constrained BO (Wang and Li 2024), RA-LSBO introduces the following weighting function,

```math
b(p)=p[1+p(1-p)],
\tag{34}
```

where $p\in[0,1]$ denotes the predicted probability of constraint satisfaction. The satisfaction of a constraint can be represented by a Bernoulli random variable with variance $p(1-p)$, which characterizes the uncertainty associated with the constraint satisfaction event. This variance reaches its maximum at $p=0.5$ and decreases as $p$ approaches either 0 or 1. Incorporating this variance into the weighting function increases the relative weights of candidate designs with greater uncertainty in constraint satisfaction. Since $b'(p)=(1-p)(1+3p)\geq0$ for $p\in[0,1]$, the weighting function preserves the ordering of the original probabilities while encouraging exploration near the predicted feasibility boundary.

Applying Eq. (34) separately to the process constraint and the remaining engineering constraints yields the feasibility weight

```math
W_{\mathrm{F}}(\boldsymbol{x})
=
b\left(p_E^{*}(\boldsymbol{x})\right)
b\left(p_{\mathrm{eng}}(\boldsymbol{x})\right),
\tag{35}
```

where $p_E^{*}(\boldsymbol{x})$ incorporates the probability of evaluation completion through the correction introduced in Section 2.4.3. The feasibility weight is used for candidate ranking, while the feasibility of an evaluated design is determined by the original engineering constraints in Eq. (1).

Once a feasible design has been identified and a sufficient number of valid objective observations have been obtained, the performance improvement potential of a candidate design can be assessed relative to the best feasible design observed so far. Let $\mathcal{F}\subseteq\mathcal{D}_f$ denote the index set of evaluated designs that satisfy all engineering constraints. Based on the standardized performance values defined in Section 2.1.3, the best observed feasible performance is given by $y^{+}=\max_{i\in\mathcal{F}}y_i$. To account for the uncertainty in the predicted performance, the potential for performance improvement is characterized by a sigmoid transformation of the standardized improvement,

```math
U(\boldsymbol{x})
=
\operatorname{sigmoid}
\left(
\frac{
\mu_y(\bar{\boldsymbol{u}})
-y^{+}
}{
\max\left[
\sigma_y(\bar{\boldsymbol{u}}),\varepsilon
\right]
}
\right),
\tag{36}
```

where $\bar{\boldsymbol{u}}$ is the normalized joint representation of candidate design $\boldsymbol{x}$, $\mu_y(\bar{\boldsymbol{u}})$ and $\sigma_y(\bar{\boldsymbol{u}})$ are the posterior mean and standard deviation of the performance surrogate, respectively, and $\varepsilon$ is a small positive constant introduced for numerical stability.

For a given predictive uncertainty, $U(\boldsymbol{x})$ increases with the predicted performance improvement. When the predicted mean exceeds the best observed feasible performance, a smaller predictive uncertainty increases $U(\boldsymbol{x})$, favoring designs with more certain performance improvements. When the predicted mean falls below the current best feasible performance, a larger predictive uncertainty increases $U(\boldsymbol{x})$, allowing further exploration of designs whose performance remains uncertain.

Combining the feasibility weight in Eq. (35) with the performance improvement potential in Eq. (36), the acquisition function of RA-LSBO is formulated as

```math
\alpha(\boldsymbol{x})=
\begin{cases}
W_{\mathrm{F}}(\boldsymbol{x}),
& \text{Feasibility search},\\[6pt]
U(\boldsymbol{x})W_{\mathrm{F}}(\boldsymbol{x}),
& \text{Performance improvement}.
\end{cases}
\tag{37}
```

During the feasibility search stage, candidate designs are ranked according to their feasibility weights to facilitate the identification of feasible designs. Once a feasible reference design and sufficient valid objective observations are available, the acquisition function incorporates the potential for performance improvement. For candidate designs with comparable performance improvement potential, those with lower risks of early termination and constraint violation receive higher acquisition values. Similarly, among designs with comparable feasibility weights, those with greater performance improvement potential are prioritized.

---

## 2.5 风险感知的潜空间贝叶斯优化流程

### 2.5.1 性能潜力与可行性联合驱动的采集策略

在有限的评价预算下，候选设计的选择取决于其性能改进潜力及满足工程约束的可能性。在优化初期，即使尚未获得可行设计，已有的部分观测仍可提供有关候选设计可行性的信息。随着可行设计及有效目标观测样本的积累，性能代理可以进一步引导优化过程向性能更优的设计区域搜索。据此，RA-LSBO 采用两阶段采集策略，优先搜索可行设计，随后进一步考虑候选设计的性能改进潜力。

候选设计的可行性由式（32）所得的修正后的过程约束满足概率及其余工程约束的满足概率共同评估。参照受约束 BO 中多约束问题的处理方法（Gardner 等，2014），在条件独立假设下，其余工程约束的联合满足概率估计为

```math
p_{\mathrm{eng}}(\boldsymbol{x})
=
\prod_{j\in\mathcal{J}_{\mathrm{eng}}}
p_j(\boldsymbol{x}),
\tag{33}
```

其中，$\mathcal{J}_{\mathrm{eng}}$ 表示除过程约束外适用于候选设计的其余工程约束的索引集合，$p_j(\boldsymbol{x})$ 表示候选设计满足第 $j$ 个约束的预测概率。

在飞行器设计优化中，最优设计可能位于一项或多项工程约束的边界上（Jonsson 等，2023）。直接采用预测得到的可行概率对候选设计进行加权，可能使优化过程倾向于选择位于可行域内部的设计，从而限制对约束边界附近潜力设计的探索。借鉴受约束 BO 中平衡探索的思想（Wang 和 Li，2024），RA-LSBO 引入以下权重函数，

```math
b(p)=p[1+p(1-p)],
\tag{34}
```

其中，$p\in[0,1]$ 表示预测得到的约束满足概率。约束满足事件可由服从伯努利分布的随机变量表征，其方差为 $p(1-p)$，反映了约束满足事件的不确定性。该方差在 $p=0.5$ 时取得最大值，并随着 $p$ 趋近于 0 或 1 而减小。将该方差引入权重函数，可以相对提高约束满足情况具有较大不确定性的候选设计的权重。由于在 $p\in[0,1]$ 范围内，$b'(p)=(1-p)(1+3p)\geq0$，该权重函数在保持原有概率大小关系的同时，有利于探索预测可行域边界附近的设计区域。

分别对过程约束及其余工程约束应用式（34），得到候选设计的可行性权重，

```math
W_{\mathrm{F}}(\boldsymbol{x})
=
b\left(p_E^{*}(\boldsymbol{x})\right)
b\left(p_{\mathrm{eng}}(\boldsymbol{x})\right),
\tag{35}
```

其中，$p_E^{*}(\boldsymbol{x})$ 已通过第 2.4.3 节所述的概率修正方法纳入评价完成概率。可行性权重用于候选设计的排序，已评价设计的实际可行性仍依据式（1）中的工程约束进行判定。

当获得可行设计且积累足够数量的有效目标观测样本后，可以当前最优可行设计为基准，评估候选设计的性能改进潜力。令 $\mathcal{F}\subseteq\mathcal{D}_f$ 表示满足全部工程约束的已评价设计的索引集合。根据第 2.1.3 节定义的标准化性能值，当前最优可行设计的性能值为 $y^{+}=\max_{i\in\mathcal{F}}y_i$。为考虑性能预测所具有的不确定性，对标准化改进量进行 Sigmoid 变换，表征候选设计的性能改进潜力，

```math
U(\boldsymbol{x})
=
\operatorname{sigmoid}
\left(
\frac{
\mu_y(\bar{\boldsymbol{u}})
-y^{+}
}{
\max\left[
\sigma_y(\bar{\boldsymbol{u}}),\varepsilon
\right]
}
\right),
\tag{36}
```

其中，$\bar{\boldsymbol{u}}$ 为候选设计 $\boldsymbol{x}$ 的归一化联合表示，$\mu_y(\bar{\boldsymbol{u}})$ 和 $\sigma_y(\bar{\boldsymbol{u}})$ 分别为性能代理的后验均值和标准差，$\varepsilon$ 为保证数值稳定性而引入的较小正数。

在预测不确定性相同的情况下，$U(\boldsymbol{x})$ 随预测性能改进量的增大而增大。当预测均值优于当前最优可行设计的性能时，较小的预测不确定性对应较大的 $U(\boldsymbol{x})$，使具有较高性能改进确定性的设计获得优先考虑。当预测均值低于当前最优可行设计的性能时，较大的预测不确定性对应较大的 $U(\boldsymbol{x})$，从而保留对性能尚不确定的设计进行进一步探索的可能性。

将式（35）所得的可行性权重与式（36）所表征的性能改进潜力相结合，RA-LSBO 的采集函数表示为

```math
\alpha(\boldsymbol{x})=
\begin{cases}
W_{\mathrm{F}}(\boldsymbol{x}),
& \text{可行设计搜索阶段},\\[6pt]
U(\boldsymbol{x})W_{\mathrm{F}}(\boldsymbol{x}),
& \text{性能改进阶段}.
\end{cases}
\tag{37}
```

在可行设计搜索阶段，根据候选设计的可行性权重进行排序，以优先获取可行设计。当获得可行基准设计且积累足够数量的有效目标观测样本后，采集函数进一步考虑候选设计的性能改进潜力。对于性能改进潜力相近的候选设计，评价中止风险和约束违反风险较低的设计将获得更高的采集函数值。类似地，对于可行性权重相近的候选设计，优先选择具有较大性能改进潜力的设计。

---

### 本节参考文献

1. Gardner JR, Kusner MJ, Xu Z, Weinberger KQ, Cunningham JP (2014). Bayesian Optimization with Inequality Constraints. *Proceedings of the 31st International Conference on Machine Learning*, 32(2), 937–945.
2. Jonsson E, Riso C, Monteiro BB, Gray AC, Martins JRRA, Cesnik CES (2023). High-Fidelity Gradient-Based Wing Structural Optimization Including Geometrically Nonlinear Flutter Constraint. *AIAA Journal*, 61(7), 3045–3061.
3. Wang S, Li K (2024). Constrained Bayesian Optimization under Partial Observations: Balanced Improvements and Provable Convergence. *Proceedings of the AAAI Conference on Artificial Intelligence*, 38(14), 15607–15615.
