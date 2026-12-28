# RA-LSBO · 引言

[论文工作区](../README.md) · [论文框架](../02_Paper_Outline.md) · [写作交接](../Handover.md)

**2026-12-28 · 已确认第 1–3 段**　英文主稿与中文对照稿按自然段一一对应。参考文献按首次引用顺序排列。

## 1 Introduction

Aircraft conceptual design involves the selection of an overall configuration and the sizing of its components to meet prescribed mission requirements. Discrete choices of airframe and propulsion layouts determine which continuous design variables are active and may further restrict their admissible ranges, giving rise to a hierarchical mixed-variable design space (Saves et al. 2026). The values of these continuous variables, in turn, influence the relative performance of competing configurations. For example, Ma et al. (2024) performed aerostructural optimization of twin-fuselage and strut-braced-wing aircraft configurations. Both configurations shared design variables describing the wing planform, airfoil geometry, and wing box structure, while the thickness-to-chord ratios of the strut sections were introduced as additional design variables only for the strut-braced-wing configuration. The optimized designs achieved fuel mass reductions of approximately 13% and 10%, respectively, relative to their corresponding baseline configurations. As the performance potential of each configuration depends on the associated design parameters, premature configuration selection may exclude promising designs that would otherwise emerge through parameter optimization. These interdependencies motivate the joint optimization of discrete configuration choices and continuous design variables within a unified hierarchical design space.

Joint optimization of discrete configuration choices and continuous design variables typically requires evaluating multiple combinations of the active continuous variables for each candidate configuration to assess its performance potential. In aircraft design, evaluating the performance and feasibility of a candidate design often requires multidisciplinary analysis (MDA) to account for the interactions among aerodynamics, structures, propulsion, and energy systems (Martins and Lambe 2013). In the aerostructural wing optimization study of Kakkar et al. (2026), a single aerodynamic analysis using a quasi-three-dimensional flow model required approximately 20 min on 160 processor cores. The computational cost of repeated multidisciplinary analyses therefore limits the number of candidate designs that can be evaluated within a given budget.

Bayesian optimization (BO) provides a sample-efficient approach to such computationally expensive design problems. By constructing a probabilistic surrogate model from previous evaluations, BO predicts the performance and associated uncertainty of a large number of candidate designs at a relatively low computational cost. An acquisition function then balances the exploitation of promising designs and the exploration of uncertain regions, directing expensive multidisciplinary analyses toward selected candidates (Jones et al. 1998). In hierarchical mixed-variable design spaces, however, the available evaluation budget is shared between exploring alternative configurations and refining the design parameters within individual configurations. As the number of candidate configurations increases, observations within individual configurations may become increasingly sparse. Such data scarcity can limit the ability of the surrogate model to capture configuration-specific relationships between design parameters and aircraft performance, potentially leading to insufficient exploration of promising configurations.

## 1 引言

飞行器概念设计需要确定飞行器的总体构型及其各部件的尺寸，以满足给定的飞行任务需求。机体布局和推进布局等离散构型选择决定了连续设计变量的激活状态，并可能进一步限制其取值范围，由此形成层级混合变量设计空间（Saves 等，2026）。反过来，连续设计变量的取值也会影响不同构型之间的相对性能。例如，Ma 等（2024）针对双机身构型和支撑翼构型开展了气动结构优化研究。两种构型均将机翼平面形状、翼型几何参数及翼盒结构参数作为设计变量，而支撑翼构型还额外引入了支撑杆截面相对厚度作为设计变量。优化后的两种构型相较于各自的初始方案，燃油质量分别降低了约13%和10%。由于各构型的性能潜力取决于与之匹配的设计参数，过早确定总体构型可能排除一些经过参数优化后才能充分展现性能潜力的设计方案。因此，有必要在统一的层级设计空间内对离散构型与连续设计变量进行联合优化。

在离散构型与连续设计变量的联合优化中，通常需要针对各候选构型评价多组有效连续变量的取值组合，以评估其性能潜力。在飞行器设计中，候选设计的性能与可行性通常需要通过多学科分析（MDA）确定，以考虑气动、结构、推进与能源系统之间的相互作用（Martins 和 Lambe，2013）。在 Kakkar 等（2026）开展的机翼气动结构优化研究中，采用准三维流动模型进行单次气动分析，在使用160个处理器核心的情况下仍需约20 min。因此，重复开展多学科分析所产生的计算成本限制了给定预算下可评价的候选设计数量。

贝叶斯优化（BO）为此类计算成本高昂的设计问题提供了一种具有较高样本效率的优化方法。通过利用已有评价数据构建概率代理模型，BO能够以较低的计算成本预测大量候选设计的性能及其不确定性。随后，采集函数通过平衡对潜力设计的开发与对不确定区域的探索，筛选出值得进一步开展昂贵多学科分析的候选设计（Jones 等，1998）。然而，在层级混合变量设计空间中，有限的评价预算需要同时用于不同构型之间的探索和各构型内部的连续参数优化。随着候选构型数量的增加，各构型内部的观测样本可能愈发稀缺。样本稀缺限制了代理模型对特定构型内设计参数与飞行器性能之间关系的刻画能力，可能导致部分具有较高性能潜力的构型得不到充分探索。

## References

Saves P, Hallé-Hannan E, Bussemaker J, Diouane Y, Bartoli N (2026) Modeling hierarchical spaces: a review and unified framework for surrogate-based architecture design. *Structural and Multidisciplinary Optimization* 69, 65. [DOI](https://doi.org/10.1007/s00158-026-04249-2)

Ma Y, Abouhamzeh M, Elham A (2024) Aerostructural Optimization and Comparative Study of Twin-Fuselage and Strut-Braced-Wing Aircraft Configurations. *Journal of Aircraft* 61(3), 839–856. [DOI](https://doi.org/10.2514/1.C037388)

Martins JRRA, Lambe AB (2013) Multidisciplinary Design Optimization: A Survey of Architectures. *AIAA Journal* 51(9), 2049–2075. [DOI](https://doi.org/10.2514/1.J051895)

Kakkar S, Heinze W, Haupt M, Radespiel R (2026) Aerostructural design of laminar and dry wings using multidisciplinary Bayesian optimization. *Structural and Multidisciplinary Optimization* 69, 202. [DOI](https://doi.org/10.1007/s00158-026-04411-w)

Jones DR, Schonlau M, Welch WJ (1998) Efficient Global Optimization of Expensive Black-Box Functions. *Journal of Global Optimization* 13, 455–492. [DOI](https://doi.org/10.1023/A:1008306431147)
