### 2.4.3 Correction of Constraint Satisfaction Probabilities

Equation (18) provides an estimate of the probability that a candidate design satisfies the $j$th engineering constraint, corresponding to the probability that the constraint function $g_j(\boldsymbol{x})$ does not exceed zero. For a process constraint, the probability of constraint satisfaction is closely related to the probability of evaluation completion.

For the monotonically accumulating physical quantity considered in Eq. (26), satisfaction of the prescribed upper bound at the evaluation endpoint implies that the same bound has been respected throughout the preceding evaluation process. Under the termination criterion defined in Eq. (25), a candidate design satisfying the process constraint therefore also completes the evaluation.

Let $R$ denote the event of evaluation completion and $E$ the event that the evaluation is completed and the process constraint is satisfied. Since $E\subseteq R$, the probability of event $E$ can be decomposed as

```math
\Pr(E\mid\boldsymbol{x},\mathcal{D})
=
\Pr(R\mid\boldsymbol{x},\mathcal{D})
\Pr(E\mid R,\boldsymbol{x},\mathcal{D}),
\tag{29}
```

where $\Pr(E\mid R,\boldsymbol{x},\mathcal{D})$ denotes the conditional probability of satisfying the process constraint given that the evaluation reaches its prescribed endpoint.

Equation (29) indicates that the probability of process constraint satisfaction already incorporates the probability of evaluation completion. Directly multiplying this probability by the updated completion probability obtained from Eq. (28) would therefore account for the risk of early termination twice.

Let $p_E(\boldsymbol{x})$ denote the calibrated probability of process constraint satisfaction obtained from Eq. (18), and $p_R^{(E)}(\boldsymbol{x})$ the corresponding calibrated probability of evaluation completion obtained from Eq. (26). Since the mean remaining net increase satisfies $\overline{T}_{\mathrm{rem}}\geq 0$, the monotonicity of the standard normal cumulative distribution function ensures that $p_j^{(0)}(\boldsymbol{x})\leq p_R^{(E,0)}(\boldsymbol{x})$. Applying the same intercept adjustment to both estimates on the log-odds scale preserves this ordering,

```math
0<p_E(\boldsymbol{x})
\leq p_R^{(E)}(\boldsymbol{x})
\leq 1.
\tag{30}
```

According to Eq. (29), the conditional probability of process constraint satisfaction given evaluation completion is estimated as

```math
p_{E\mid R}(\boldsymbol{x})
=
\frac{p_E(\boldsymbol{x})}
{p_R^{(E)}(\boldsymbol{x})}.
\tag{31}
```

The GP classification model assigns the same completion label to all completed evaluations, irrespective of their final constraint values. The process constraint model further distinguishes these designs through their quantitative constraint observations. Accordingly, RA-LSBO retains the conditional probability estimated by the process constraint model and replaces its original completion probability with the adaptively weighted estimate obtained from Eq. (28). The corrected probability of process constraint satisfaction is given by

```math
p_E^{*}(\boldsymbol{x})
=
\frac{p_E(\boldsymbol{x})}
{p_R^{(E)}(\boldsymbol{x})}
p_R^{*}(\boldsymbol{x}),
\tag{32}
```

where $p_E^{*}(\boldsymbol{x})$ denotes the corrected probability that the candidate design completes the evaluation and satisfies the process constraint.

Equations (30)–(32) ensure that the corrected probability satisfies $0\leq p_E^{*}(\boldsymbol{x})\leq p_R^{*}(\boldsymbol{x})\leq 1$, preserving the probability ordering implied by the inclusion relationship between the two events. When the updated completion probability coincides with the original estimate from the process constraint model, the probability of process constraint satisfaction remains unchanged. Otherwise, the correction adjusts this probability in proportion to the change in the estimated completion probability. The corrected probability of process constraint satisfaction, together with the predicted satisfaction probabilities of the remaining engineering constraints, provides a basis for assessing candidate feasibility.

Within the performance–risk dual-surrogate architecture, both surrogates share the joint representation of hierarchical mixed design variables while exploiting the observations available for their respective prediction targets. The performance surrogate utilizes valid objective observations to predict aircraft performance and the associated uncertainty. The risk surrogate incorporates both complete and partial constraint observations, together with evaluation completion records, to estimate the probabilities of evaluation completion and constraint satisfaction. Through the hierarchical kernel, partial observations obtained from an evaluation terminated before an objective value becomes available can also contribute to risk prediction for candidate designs across related configurations. Partial observations from individual evaluations can thus inform optimization decisions across aircraft configurations. By jointly assessing the potential for performance improvement and the likelihood of obtaining feasible designs, RA-LSBO provides a unified basis for the joint optimization of discrete aircraft configurations and continuous design variables under a limited evaluation budget.

---

### 2.4.3 约束满足概率的修正

式（18）给出了候选设计满足第 $j$ 个工程约束的概率估计，即约束函数 $g_j(\boldsymbol{x})$ 不大于零的概率。对于过程约束，其约束满足概率与评价完成概率密切相关。

对于式（26）所考虑的单调累积物理量，若其在评价终点处满足规定的上限约束，则该物理量在此前的评价过程中也始终满足该约束。因此，在式（25）所定义的评价中止条件下，满足该过程约束的候选设计也能够完成评价。

令 $R$ 表示评价完成事件，$E$ 表示评价完成且满足过程约束的事件。由于 $E\subseteq R$，事件 $E$ 的发生概率可分解为

```math
\Pr(E\mid\boldsymbol{x},\mathcal{D})
=
\Pr(R\mid\boldsymbol{x},\mathcal{D})
\Pr(E\mid R,\boldsymbol{x},\mathcal{D}),
\tag{29}
```

其中，$\Pr(E\mid R,\boldsymbol{x},\mathcal{D})$ 表示在评价过程到达预定终点的条件下，候选设计满足过程约束的条件概率。

由式（29）可知，过程约束满足概率中已经包含评价完成概率。若直接将其与式（28）更新后的评价完成概率相乘，将导致评价提前中止的风险被重复计入。

令 $p_E(\boldsymbol{x})$ 表示由式（18）获得并经过校准的过程约束满足概率，$p_R^{(E)}(\boldsymbol{x})$ 表示由式（26）获得并经过校准的相应评价完成概率。由于平均剩余净增量满足 $\overline{T}_{\mathrm{rem}}\geq 0$，根据标准正态分布累积分布函数的单调性，可得 $p_j^{(0)}(\boldsymbol{x})\leq p_R^{(E,0)}(\boldsymbol{x})$。在对数几率尺度上对两种概率估计采用相同的截距修正，可以保持两者之间的大小关系，即

```math
0<p_E(\boldsymbol{x})
\leq p_R^{(E)}(\boldsymbol{x})
\leq 1.
\tag{30}
```

根据式（29），在评价完成条件下，候选设计满足过程约束的条件概率估计为

```math
p_{E\mid R}(\boldsymbol{x})
=
\frac{p_E(\boldsymbol{x})}
{p_R^{(E)}(\boldsymbol{x})}.
\tag{31}
```

GP 分类模型对所有完成评价的设计赋予相同的评价完成标签，而过程约束模型能够利用约束的定量观测信息进一步区分这些设计的约束满足情况。因此，RA-LSBO 保留过程约束模型所估计的条件概率，并利用式（28）所得的自适应加权预测结果替换原有的评价完成概率。修正后的过程约束满足概率为

```math
p_E^{*}(\boldsymbol{x})
=
\frac{p_E(\boldsymbol{x})}
{p_R^{(E)}(\boldsymbol{x})}
p_R^{*}(\boldsymbol{x}),
\tag{32}
```

其中，$p_E^{*}(\boldsymbol{x})$ 表示修正后候选设计完成评价且满足过程约束的概率。

由式（30）至式（32）可得，修正后的概率满足 $0\leq p_E^{*}(\boldsymbol{x})\leq p_R^{*}(\boldsymbol{x})\leq 1$，保持了两种事件包含关系所对应的概率大小关系。当更新后的评价完成概率与过程约束模型原有的估计结果一致时，过程约束满足概率保持不变。当两者存在差异时，过程约束满足概率随评价完成概率的相对变化进行相应调整。修正后的过程约束满足概率与其余工程约束的满足概率共同为候选设计的可行性评估提供依据。

在性能–风险双代理架构中，两类代理采用统一的层级混合设计变量联合表示，并分别利用与各自预测目标相对应的观测信息。性能代理利用有效目标观测值预测飞行器性能及其不确定性。风险代理综合利用完整约束观测、部分约束观测及评价完成记录，估计候选设计的评价完成概率与约束满足概率。通过层级核函数，即使评价在获得目标值之前中止，其所提供的部分观测仍可用于相关构型下候选设计的风险预测。由此，单次评价所获得的部分观测能够进一步参与跨构型优化决策。通过综合评估候选设计的性能改进潜力与获得可行设计的可能性，RA-LSBO 为有限评价预算下飞行器离散构型与连续设计变量的联合优化提供了统一的决策依据。
