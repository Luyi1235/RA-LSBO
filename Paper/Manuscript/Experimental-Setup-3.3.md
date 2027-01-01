## 3.3 Comparison Methods, Ablation Settings, and Evaluation Metrics

Given the hierarchical structure of aircraft design spaces and the partial observations resulting from premature evaluation termination, ArchSBO (Bussemaker et al., 2025) and CBOB (Wang and Li, 2024) are selected for comparison with RA-LSBO to represent approaches developed for hierarchical mixed-variable optimization and constrained optimization under partial observations, respectively. In addition, logCEI (Ament et al., 2023), a mixed-variable genetic algorithm (GA), and random search are selected as representatives of conventional constrained Bayesian optimization, evolutionary optimization, and random sampling, respectively.

For each optimization problem, 20 independent runs are performed for each algorithm, with a budget of 64 evaluations per run. All algorithms share the same eight initial designs within each corresponding run and independently select the remaining 56 designs. Prematurely terminated evaluations are included in the evaluation budget.

Three ablation variants of RA-LSBO are constructed to investigate the contributions of partial observations, cross-layout risk sharing, and process-risk weighting to optimization performance. Table X summarizes the modifications introduced in each variant. The ablation studies follow the same initialization procedure and evaluation budget as the algorithm comparisons.

**Table X.** Ablation variants of RA-LSBO.

| Ablation variant | Modification |
| --- | --- |
| w/o Censored Observations | Excludes the lower bounds on terminal constraint values inferred from interrupted evaluations from risk surrogate training. |
| w/o Cross-Layout Risk Sharing | Restricts risk surrogate training to observations from the same configuration branch. |
| w/o Process-Risk Weighting | Retains risk prediction but removes the influence of process-risk estimates on candidate selection. |

Optimization performance is assessed using the convergence curves of the best feasible objective values and the mean and standard deviation of the final best feasible objective values across independent runs. The target attainment rate and the normalized area under the target attainment curve (AUC) characterize the efficiency with which different objective targets are reached throughout the optimization process. The proportion of feasible designs among the evaluations following initialization is used to assess the ability of each algorithm to identify feasible designs. The Brier score (Brier, 1950) measures the accuracy of probabilistic risk predictions by quantifying the mean squared difference between predicted probabilities and observed binary outcomes.

## 3.3 对比方法、消融设置与评价指标

考虑到飞行器设计空间的层级结构及评价中止引起的部分观测问题，本文分别选取面向层级混合变量优化的 ArchSBO（Bussemaker 等，2025）和面向部分观测下约束优化的 CBOB（Wang 和 Li，2024）与 RA-LSBO 进行比较。此外，选取 logCEI（Ament 等，2023）、混合变量遗传算法（GA）及随机搜索（Random Search），分别作为常规约束贝叶斯优化、进化优化及随机采样方法的代表。

对于每个优化问题，各算法均独立运行 20 次，每次运行的评价预算为 64 次。各算法在对应的独立运行中采用相同的 8 个初始设计，随后分别选取其余 56 个候选设计。提前中止的评价同样计入评价预算。

为考察部分观测、跨构型风险信息共享及过程风险加权对优化性能的影响，本文构建了三种 RA-LSBO 消融变体，具体设置见表 X。消融实验与算法对比实验采用相同的初始化方式及评价预算。

**表 X**　RA-LSBO 消融实验设置

| 消融变体 | 修改方式 |
| --- | --- |
| w/o Censored Observations | 风险代理模型的训练不再使用由中止评价推断的约束终值下界。 |
| w/o Cross-Layout Risk Sharing | 风险代理模型仅利用同一构型分支内的观测信息进行训练。 |
| w/o Process-Risk Weighting | 保留风险预测，取消过程风险预测结果对候选设计选择的影响。 |

采用最优可行目标值的收敛曲线以及多次独立运行所得最终最优可行目标值的均值与标准差评价算法的优化性能。采用目标达标率及其归一化曲线下面积（AUC）衡量算法在优化过程中达到不同目标阈值的效率。通过初始化后可行设计占全部评价设计的比例，考察各算法获取可行设计的能力。采用 Brier 评分（Brier，1950）衡量预测概率与实际二元观测结果之间的均方误差，以评价风险预测的准确性。
