## 2.3 Cross-Configuration Risk Information Sharing via a Hierarchical Kernel

### 2.3.1 Configuration Hierarchy and Kernel Construction

Incorporating partial observations from incomplete evaluations into the risk surrogate increases the number of samples available for predicting constraint responses. However, in a hierarchical mixed-variable design space, the limited evaluation budget is distributed across multiple candidate configurations, leaving some configurations sparsely sampled. Aircraft configurations with similar structural or functional characteristics may exhibit similar trends in their constraint responses as their common design variables vary. Observations from related configurations can therefore inform the prediction of constraint responses for sparsely sampled configurations, provided that differences in their feasibility boundaries arising from discrete configuration choices are taken into account.

The discrete variables defining an aircraft configuration exhibit hierarchical dependencies. Higher-level discrete choices, such as the propulsion layout, define configuration families. Within each family, each distinct combination of values of the active discrete variables defines a configuration branch.

Drawing on the group kernel formulation for categorical inputs proposed by Roustant et al. (2020), RA-LSBO constructs a hierarchical covariance function that accounts for design similarity, configuration family membership, and configuration branch membership. For two candidate designs $\boldsymbol{x}$ and $\boldsymbol{x}'$, the covariance function of the $j$th constraint is expressed as

```math
k_{g_j}(\boldsymbol{x},\boldsymbol{x}')
=
w_{\mathrm{s}}k_{\mathrm{s}}(\boldsymbol{x},\boldsymbol{x}')
+
w_{\mathrm{f}}\mathbb{I}(a=a')
+
w_{\mathrm{b}}\mathbb{I}(b=b'),
\tag{19}
```

where $k_{\mathrm{s}}$ denotes the shared kernel, $a$ and $a'$ identify the configuration families of the two designs, and $b$ and $b'$ identify their respective configuration branches. The indicator function $\mathbb{I}(\cdot)$ takes a value of 1 when the specified condition is satisfied and 0 otherwise. The nonnegative weights $w_{\mathrm{s}}$, $w_{\mathrm{f}}$, and $w_{\mathrm{b}}$ control the contributions of the shared, family-specific, and branch-specific covariance components, respectively, with $w_{\mathrm{s}}+w_{\mathrm{f}}+w_{\mathrm{b}}=1$.

The shared kernel characterizes the similarity between candidate designs through their joint representations and ordinal configuration variables. The joint representation captures differences in latent configuration features, continuous design variables, and their activation patterns. Ordinal configuration variables, such as the number of propulsors, provide additional information about the physical differences between configurations. The shared kernel is defined as

```math
k_{\mathrm{s}}(\boldsymbol{x},\boldsymbol{x}')
=
\eta k_u(\bar{\boldsymbol{u}},\bar{\boldsymbol{u}}')
+
(1-\eta)
\exp\left[
-\frac{(q-q')^2}{2}
\right],
\tag{20}
```

where $\bar{\boldsymbol{u}}$ and $\bar{\boldsymbol{u}}'$ are the normalized joint representations of the two designs introduced in Section 2.1.1, $q$ and $q'$ denote the scaled coordinates of the ordinal configuration variable, and $\eta\in[0,1]$ controls the relative contributions of the two components. The kernel $k_u$ is a weighted combination of a Matérn kernel defined over the joint representation and individual Matérn kernels defined over each continuous design variable and its activation mask.

For designs belonging to different configuration families, the covariance is determined by the shared kernel. Designs within the same family receive an additional covariance contribution of $w_{\mathrm{f}}$, while those within the same branch receive a further contribution of $w_{\mathrm{b}}$. This hierarchical structure allows the risk surrogate to capture common trends in constraint responses across configurations while retaining variations specific to individual families and branches.

---

## 2.3 基于层级核的跨构型风险信息共享

### 2.3.1 构型层级关系与核函数构造

将不完整评价中的部分观测纳入风险代理模型，可以增加用于约束响应预测的样本数量。然而，在层级混合变量设计空间中，有限的评价预算需要分配给不同的候选构型，单个构型所能获得的观测样本仍可能较少。具有相似结构或功能特征的飞行器构型，其约束响应随共有设计变量的变化可能呈现相似的规律。因此，可以利用相关构型已有的观测信息辅助预测样本稀缺构型的约束响应，同时需要考虑离散构型选择所导致的可行边界差异。

飞行器的离散构型变量具有层级依赖关系。根据推进布局等上层离散变量的取值，可将飞行器构型划分为不同的构型族。在每个构型族内，有效离散变量的每一种取值组合对应一个构型分支。

借鉴 Roustant 等（2020）针对类别变量提出的分组核建模方法，RA-LSBO 综合考虑候选设计之间的相似性及其所属的构型族与构型分支，构建层级协方差函数。对于两个候选设计 $\boldsymbol{x}$ 和 $\boldsymbol{x}'$，第 $j$ 个约束的协方差函数表示为

```math
k_{g_j}(\boldsymbol{x},\boldsymbol{x}')
=
w_{\mathrm{s}}k_{\mathrm{s}}(\boldsymbol{x},\boldsymbol{x}')
+
w_{\mathrm{f}}\mathbb{I}(a=a')
+
w_{\mathrm{b}}\mathbb{I}(b=b'),
\tag{19}
```

其中，$k_{\mathrm{s}}$ 为共享核，$a$ 和 $a'$ 分别表示两个候选设计所属的构型族，$b$ 和 $b'$ 分别表示其所属的构型分支。指示函数 $\mathbb{I}(\cdot)$ 在给定条件成立时取 1，否则取 0。非负权重 $w_{\mathrm{s}}$、$w_{\mathrm{f}}$ 和 $w_{\mathrm{b}}$ 分别控制共享核、构型族核及构型分支核对协方差的贡献，且满足 $w_{\mathrm{s}}+w_{\mathrm{f}}+w_{\mathrm{b}}=1$。

共享核通过联合设计表示与有序构型变量刻画候选设计之间的相似性。联合设计表示反映了构型潜空间特征、连续设计变量及其激活状态的差异。推进器数量等有序构型变量则进一步提供了表征构型间物理差异的信息。共享核定义为

```math
k_{\mathrm{s}}(\boldsymbol{x},\boldsymbol{x}')
=
\eta k_u(\bar{\boldsymbol{u}},\bar{\boldsymbol{u}}')
+
(1-\eta)
\exp\left[
-\frac{(q-q')^2}{2}
\right],
\tag{20}
```

其中，$\bar{\boldsymbol{u}}$ 和 $\bar{\boldsymbol{u}}'$ 为第 2.1.1 节介绍的两个候选设计的归一化联合设计表示，$q$ 和 $q'$ 分别为有序构型变量经过尺度变换后的坐标，$\eta\in[0,1]$ 控制两部分的相对贡献。核函数 $k_u$ 由作用于联合设计表示的 Matérn 核与分别作用于各连续设计变量及其激活掩码的 Matérn 核加权组合而成。

对于属于不同构型族的候选设计，其协方差由共享核决定。属于同一构型族的候选设计具有额外的协方差贡献 $w_{\mathrm{f}}$，而属于同一构型分支的候选设计则进一步具有协方差贡献 $w_{\mathrm{b}}$。通过这一层级结构，风险代理模型能够在刻画不同构型约束响应共性规律的同时，保留各构型族及构型分支特有的响应差异。

---

### 本节新增参考文献

Roustant O, Padonou E, Deville Y, Clément A, Perrin G, Giorla J, Wynn H (2020). Group kernels for Gaussian process metamodels with categorical inputs. *SIAM/ASA Journal on Uncertainty Quantification*, 8(2), 775–806.
