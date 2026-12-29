### 2.5.2 Joint Search in the Latent Space and Evaluation Feedback Update

The acquisition function introduced in Section 2.5.1 provides a common criterion for comparing candidate designs across different aircraft configurations. Since the performance potential of each configuration depends on its associated continuous design variables, RA-LSBO conducts a joint search over the configuration latent variables and the continuous design variables.

During global exploration, the discrete configuration selection problem is transformed into a continuous search problem in the latent space through the VAE introduced in Section 2.1. In the performance improvement stage, the acquisition function defined in Eq. (37) is optimized jointly over the configuration latent variables $\boldsymbol{z}$ and the continuous design variables $\boldsymbol{x}_c$. The resulting latent vectors are mapped back to discrete aircraft configurations using the VAE decoder. For each decoded configuration $\boldsymbol{x}_d$, the activation mask $\boldsymbol{m}_c(\boldsymbol{x}_d)$ and the admissible domain $\Omega_c(\boldsymbol{x}_d)$ are determined according to the hierarchical relationships among the design variables.

The joint representation of each candidate design is subsequently constructed according to Eq. (4), and its acquisition value is computed using the predictions of the performance and risk surrogates. Promising configuration branches are selected for local search, during which the discrete configurations are fixed and the acquisition function is further optimized over the active continuous design variables. This joint search strategy combines the exploration of alternative aircraft configurations with the refinement of continuous design variables within individual configuration branches.

Let $\mathcal{X}_t$ denote the set of candidate designs remaining after duplicate removal and preliminary engineering screening following $t$ evaluations. The next candidate design for multidisciplinary evaluation is selected as

```math
\boldsymbol{x}_{t+1}
\in
\underset{\boldsymbol{x}\in\mathcal{X}_t}
{\operatorname{arg\,max}}\;
\alpha_t(\boldsymbol{x}),
\tag{38}
```

where $\alpha_t(\boldsymbol{x})$ denotes the acquisition function constructed from the performance and risk predictions available after $t$ evaluations.

Following each multidisciplinary evaluation, the available observations are incorporated into the corresponding surrogate models. Valid objective observations contribute to performance-aware latent-space learning and performance surrogate modeling. The risk surrogate incorporates the observed constraint values, the lower bounds on final constraint values derived from partial observations, and the evaluation completion records. The completion probabilities predicted before the evaluation are compared with the observed completion status to update the adaptive weight in Eq. (27).

As additional completed evaluations become available, the remaining net changes associated with previously terminated evaluations can be re-estimated using Eqs. (14)–(16). The corresponding regression targets and observation variances are updated accordingly. Through the hierarchical kernel, these updated observations contribute to risk predictions across related configurations, thereby influencing the selection of subsequent candidate designs.

Figure 3 illustrates the overall optimization procedure of RA-LSBO. Following the evaluation of the initial designs, surrogate modeling, candidate selection, and multidisciplinary evaluation are repeated until the prescribed evaluation budget $N$ is exhausted. Each multidisciplinary evaluation, including an evaluation terminated prematurely, counts toward the evaluation budget. The best feasible design obtained throughout the optimization process is retained as the final solution.

**[Insert Fig. 3 here]**

**Fig. 3** Flowchart of the RA-LSBO optimization procedure

---

### 2.5.2 潜空间联合搜索与评价反馈更新

第 2.5.1 节所提出的采集函数为不同飞行器构型下候选设计的比较提供了统一的准则。由于各构型的性能潜力取决于与之匹配的连续设计变量，RA-LSBO 对构型潜变量与连续设计变量进行联合搜索。

在全局探索过程中，通过第 2.1 节介绍的 VAE 将离散构型选择问题转化为潜空间中的连续搜索问题。在性能改进阶段，对构型潜变量 $\boldsymbol{z}$ 与连续设计变量 $\boldsymbol{x}_c$ 进行联合搜索，以最大化式（37）所定义的采集函数。通过 VAE 解码器将搜索得到的潜向量映射回离散飞行器构型。对于每个解码得到的构型 $\boldsymbol{x}_d$，根据设计变量之间的层级关系确定相应的激活掩码 $\boldsymbol{m}_c(\boldsymbol{x}_d)$ 及连续设计变量的取值域 $\Omega_c(\boldsymbol{x}_d)$。

随后，根据式（4）构建各候选设计的联合表示，并利用性能代理与风险代理的预测结果计算相应的采集函数值。选取具有较大优化潜力的构型分支进行局部搜索，在保持离散构型不变的情况下，进一步对有效连续设计变量进行采集函数优化。通过上述联合搜索策略，在探索不同飞行器构型的同时，实现各构型分支内连续设计变量的精细优化。

令 $\mathcal{X}_t$ 表示已进行 $t$ 次评价后，经过去重与工程预筛选所得到的候选设计集合，则下一次进行多学科评价的候选设计为

```math
\boldsymbol{x}_{t+1}
\in
\underset{\boldsymbol{x}\in\mathcal{X}_t}
{\operatorname{arg\,max}}\;
\alpha_t(\boldsymbol{x}),
\tag{38}
```

其中，$\alpha_t(\boldsymbol{x})$ 表示依据已有 $t$ 次评价所获得的性能与风险预测结果构建的采集函数。

每次多学科评价结束后，根据所获得的观测信息更新相应的代理模型。有效目标观测值用于性能感知的潜空间学习及性能代理建模。风险代理则综合利用已观测的约束值、由部分观测确定的约束终值下界及评价完成记录。将评价前预测的评价完成概率与实际评价完成状态进行比较，更新式（27）中的自适应权重。

随着完整评价样本的增加，可根据式（14）至（16）重新估计此前中止评价所对应的剩余净增量，并相应更新其回归目标及观测方差。通过层级核函数，更新后的观测信息可进一步用于相关构型的风险预测，进而影响后续候选设计的选择。

RA-LSBO 的整体优化流程如图 3 所示。完成初始样本评价后，重复进行代理建模、候选设计选择及多学科评价，直至达到预设的评价预算 $N$。每次多学科评价均计入评价预算，其中包括提前中止的评价。将整个优化过程中获得的最优可行设计作为最终优化结果。

**[此处插入图 3]**

**图 3** RA-LSBO 优化流程图
