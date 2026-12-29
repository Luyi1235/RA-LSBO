## 2.4 Performance–Risk Dual-Surrogate Architecture

### 2.4.1 Observations and Prediction Targets of the Performance and Risk Surrogates

The hierarchical kernel introduced in Section 2.3 enables RA-LSBO to predict the risk of constraint violation for candidate designs across aircraft configurations. Under a limited evaluation budget, candidate selection also requires an assessment of the potential for performance improvement. The designs available for performance and risk modeling may differ under partial observations, as evaluations terminated before an objective value is obtained can still provide information about constraint satisfaction. To accommodate these differences, RA-LSBO constructs a performance–risk dual-surrogate architecture in the joint design space, as illustrated in Fig. 2.

**[Insert Fig. 2 here]**

**Fig. 2** Performance–risk dual-surrogate architecture under partial observations

Both surrogates employ the joint design representation introduced in Section 2.1.1. The performance surrogate is trained using the available objective observations. The posterior mean obtained from Eq. (9) and the standard deviation derived from the posterior variance in Eq. (10) characterize the predicted performance of a candidate design and the associated uncertainty, respectively, providing a basis for assessing its potential for performance improvement.

The risk surrogate incorporates complete and partial constraint observations together with evaluation completion records. For partial observations that establish lower bounds on final constraint values, the corresponding final values and their uncertainties are estimated following Section 2.2. The hierarchical kernel introduced in Section 2.3 enables risk information sharing across related configurations. The resulting constraint predictions are used to estimate the probability of satisfying each engineering constraint.

In addition to constraint satisfaction, the likelihood of obtaining a complete evaluation influences the allocation of the evaluation budget. For a candidate design $\boldsymbol{x}$, the probability of evaluation completion is defined as

```math
p_R(\boldsymbol{x})
=
\Pr\left(
R\mid\boldsymbol{x},\mathcal{D}
\right),
\tag{24}
```

where $R$ denotes the event that the evaluation reaches its prescribed endpoint, and $\mathcal{D}$ represents the available evaluation data.

The completion status of each evaluation provides a direct observation of whether $R$ has occurred. Engineering constraints whose violation can trigger early termination during the evaluation process are referred to as process constraints. The evolution of the corresponding constrained physical quantities can be used to estimate the likelihood of violating these constraints before the prescribed endpoint, providing complementary information for predicting the probability of evaluation completion.

---

## 2.4 性能–风险双代理架构

### 2.4.1 性能–风险双代理的观测信息与预测目标

基于第 2.3 节构建的层级核，RA-LSBO 能够跨构型预测候选设计的约束违反风险。在有限的评价预算下，候选设计的选择还需要考虑其性能改进潜力。由于评价在获得目标值之前中止时仍可提供有关约束满足情况的信息，部分观测条件下可用于性能建模与风险建模的设计样本可能有所不同。为充分利用两类预测所需的观测信息，RA-LSBO 在联合设计空间中构建了性能–风险双代理架构，如图 2 所示。

**[此处插入图 2]**

**图 2** 部分观测条件下的性能–风险双代理架构

两类代理均采用第 2.1.1 节介绍的联合设计表示。性能代理利用已有的有效目标观测值进行训练。由式（9）获得的后验均值与由式（10）中的后验方差得到的标准差分别表征候选设计的预测性能及其不确定性，为评估候选设计的性能改进潜力提供依据。

风险代理综合利用完整约束观测、部分约束观测及评价完成记录。对于能够确定约束终值下界的部分观测，采用第 2.2 节提出的方法估计相应的约束终值及其不确定性。通过第 2.3 节构建的层级核函数实现相关构型之间的风险信息共享，进而根据约束响应的预测结果估计候选设计满足各项工程约束的概率。

除约束满足概率外，候选设计的评价完成概率也是分配评价预算的重要依据。对于候选设计 $\boldsymbol{x}$，其评价完成概率定义为

```math
p_R(\boldsymbol{x})
=
\Pr\left(
R\mid\boldsymbol{x},\mathcal{D}
\right),
\tag{24}
```

其中，$R$ 表示评价过程到达预定终点的事件，$\mathcal{D}$ 表示已有的评价数据。

每次评价的完成状态为事件 $R$ 是否发生提供了直接观测信息。对于在评价过程中判定违反后可能触发评价中止的工程约束，本文将其称为过程约束。相应受约束物理量的演化规律可用于估计候选设计在到达预定评价终点之前违反过程约束的可能性，从而为评价完成概率的预测提供补充信息。
