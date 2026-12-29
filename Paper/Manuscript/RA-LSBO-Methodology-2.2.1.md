## 2.2 Modeling the Risk of Constraint Violation from Partial Observations

### 2.2.1 Deriving Lower Bounds on Final Constraint Values from Partial Observations

A binary constraint violation indicator assigns the same label to all designs that violate a given constraint, regardless of the magnitude of the violation. In multidisciplinary aircraft design, observations of the constrained physical quantity obtained prior to evaluation termination can provide additional information on the extent of constraint violation. The extent to which these observations constrain the final value depends on the physical relationships governing the evolution of the quantity during the remaining evaluation process.

Consider an engineering constraint in Eq. (1) expressed in terms of an upper limit on a physical quantity,

```math
g_j(\boldsymbol{x}_c,\boldsymbol{x}_d)
=S_{\mathrm{final}}-B\leq 0,
\tag{11}
```

where $S_{\mathrm{final}}$ denotes the final value of the constrained physical quantity, and $B$ is its prescribed upper limit. The dependence of $S_{\mathrm{final}}$ on the design variables is omitted for brevity.

When an evaluation terminates prematurely, the final value of the constrained physical quantity can be decomposed as

```math
S_{\mathrm{final}}
=S_{\mathrm{obs}}+T_{\mathrm{rem}},
\tag{12}
```

where $S_{\mathrm{obs}}$ denotes the observed value of the physical quantity at termination, and $T_{\mathrm{rem}}$ represents the net change in the physical quantity over the remaining evaluation process. Although $T_{\mathrm{rem}}$ is unobserved, its range may be constrained by the underlying physical relationships. If a lower bound $\underline{T}_{\mathrm{rem}}$ on the remaining net change can be established, the corresponding lower bound on the final constraint value is given by

```math
\underline{g}_j
=S_{\mathrm{obs}}+\underline{T}_{\mathrm{rem}}-B
\leq g_j(\boldsymbol{x}_c,\boldsymbol{x}_d),
\tag{13}
```

where $\underline{g}_j$ denotes the lower bound on the final value of the $j$th constraint derived from partial observations.

For physical quantities that accumulate monotonically throughout the evaluation process, the remaining net change satisfies $T_{\mathrm{rem}}\geq 0$, and $\underline{T}_{\mathrm{rem}}$ can be set to zero. For example, in an electric aircraft mission without energy recovery, the cumulative energy delivered by the battery prior to evaluation termination constitutes a lower bound on the battery energy required for the entire mission.

When $\underline{g}_j>0$, the constraint is violated by at least $\underline{g}_j$, irrespective of the subsequent evolution of the physical quantity. When $\underline{g}_j\leq 0$, the lower bound alone is insufficient to determine whether the constraint is satisfied. The lower bound therefore retains quantitative information on the extent of constraint violation beyond that provided by a binary indicator.

For a completed evaluation, the final constraint value is directly available. For an incomplete evaluation, the uncertainty in the final constraint value arises from the unobserved remaining net change. The differences between the final values and the values observed at corresponding points in completed evaluations provide information on the distribution of $T_{\mathrm{rem}}$. This information can be combined with partial observations to estimate the final constraint values of designs whose evaluations terminate prematurely and quantify the associated uncertainty.

---

## 2.2 基于部分观测的约束风险建模

### 2.2.1 由部分观测确定约束终值下界

对于违反同一约束的设计，无论其约束违反程度如何，二元约束违反指标均赋予其相同的标签。在飞行器多学科设计中，评价中止前获得的受约束物理量的观测值可以提供有关约束违反程度的额外信息。这些观测值对物理量终值的限定程度取决于该物理量在剩余评价过程中的演化规律。

考虑式（1）中由某一物理量的上限所定义的工程约束，

```math
g_j(\boldsymbol{x}_c,\boldsymbol{x}_d)
=S_{\mathrm{final}}-B\leq 0,
\tag{11}
```

其中，$S_{\mathrm{final}}$ 为受约束物理量的终值，$B$ 为该物理量的规定上限。为简化表述，省略 $S_{\mathrm{final}}$ 对设计变量的依赖关系。

当评价提前中止时，受约束物理量的终值可分解为

```math
S_{\mathrm{final}}
=S_{\mathrm{obs}}+T_{\mathrm{rem}},
\tag{12}
```

其中，$S_{\mathrm{obs}}$ 为评价中止时该物理量的观测值，$T_{\mathrm{rem}}$ 为该物理量在剩余评价过程中的净增量。尽管 $T_{\mathrm{rem}}$ 尚未观测到，其取值范围仍可能受到相应物理规律的约束。若能够确定剩余净增量的下界 $\underline{T}_{\mathrm{rem}}$，则相应的约束终值下界为

```math
\underline{g}_j
=S_{\mathrm{obs}}+\underline{T}_{\mathrm{rem}}-B
\leq g_j(\boldsymbol{x}_c,\boldsymbol{x}_d),
\tag{13}
```

其中，$\underline{g}_j$ 表示由部分观测确定的第 $j$ 个约束的终值下界。

对于在评价过程中单调累积的物理量，剩余净增量满足 $T_{\mathrm{rem}}\geq 0$，此时可取 $\underline{T}_{\mathrm{rem}}=0$。例如，在不考虑能量回收的电动飞机飞行任务中，评价中止前电池的累计输出能量构成完成整个飞行任务所需电池输出能量的下界。

当 $\underline{g}_j>0$ 时，无论该物理量在后续评价过程中如何变化，均可确定相应约束已被违反，且违反程度至少为 $\underline{g}_j$。当 $\underline{g}_j\leq 0$ 时，仅凭该下界尚无法确定相应约束最终能否得到满足。因此，与二元约束违反指标相比，约束终值下界进一步保留了有关约束违反程度的定量信息。

对于完整评价，可以直接获得约束终值。对于不完整评价，约束终值的不确定性来源于尚未观测到的剩余净增量。已有完整评价中物理量的终值与相应评价位置处观测值之间的差值，可以提供有关 $T_{\mathrm{rem}}$ 分布的信息。将这些信息与部分观测相结合，可以估计评价提前中止的设计所对应的约束终值及其不确定性。
