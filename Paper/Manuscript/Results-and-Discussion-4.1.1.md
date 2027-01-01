### 4.1.1 Performance Comparison of Optimization Algorithms

After 32 evaluations, RA-LSBO achieves a lower mean best feasible mission time than logCEI, GA, and random search do after 64 evaluations (Fig. 8(a)). At the full budget, RA-LSBO has the lowest mean (47.17 min), 0.72% below ArchSBO and 1.30% below CBOB. The reductions relative to logCEI, GA, and random search are 4.60%, 5.26%, and 5.18%, respectively.

![Fig. 8(a) Convergence of the mean best feasible mission time. Shading indicates the interquartile range.](https://github.com/Luyi1235/RA-LSBO/blob/cce23e43ca04668e99d6dab5364c70938a95be42/results/r9-final/paper/visualizations/analytical-v04/external/01_Convergence.png?raw=true)

**Fig. 8(a)** Convergence of the mean best feasible mission time. Shading indicates the interquartile range.

RA-LSBO also meets the mission time targets earlier (Fig. 9). At 32 evaluations, its target attainment rate is 65.7%, 16.6 percentage points higher than that of second-ranked ArchSBO. At 64 evaluations, RA-LSBO leads by 3.5 percentage points (77.9% vs. 74.4%).

The gap in target attainment emerges early, when few mission times are available to train the performance surrogate. Even then, terminated evaluations can guide the search. RA-LSBO uses the energy overrun at termination as a lower bound on the final constraint violation to update risk predictions for related configurations. Among designs with similar potential to shorten the mission, the acquisition function in Eq. (37) favors those more likely to finish within the energy budget. This helps RA-LSBO meet tighter mission time targets earlier.

![Fig. 9 Target attainment rates for the six optimization algorithms.](https://github.com/Luyi1235/RA-LSBO/blob/cce23e43ca04668e99d6dab5364c70938a95be42/results/r9-final/paper/visualizations/analytical-v04/external/02_Target_Attainment.png?raw=true)

**Fig. 9** Target attainment rates for the six optimization algorithms.

At 64 evaluations, the standard deviation of the best feasible mission time for RA-LSBO is 0.75 min, 40.5%–61.1% lower than for the other five algorithms (Fig. 10). The distributions for RA-LSBO, ArchSBO, and CBOB overlap at short mission times, but the shorter right tail for RA-LSBO indicates that it finds such designs more consistently across runs.

The weighting in Eq. (34) helps explain this consistency. Designs likely to exceed the energy limit receive little weight, reducing the risk that repeated early terminations stall the search. The relative increase over direct probability weighting peaks at a 50% probability of satisfying the energy constraint, encouraging exploration of high-speed designs near the boundary.

![Fig. 10 Distribution of the best feasible mission time after 64 evaluations. Each point represents one run.](https://github.com/Luyi1235/RA-LSBO/blob/cce23e43ca04668e99d6dab5364c70938a95be42/results/r9-final/paper/visualizations/analytical-v04/external/03_Raincloud_N64.png?raw=true)

**Fig. 10** Distribution of the best feasible mission time after 64 evaluations. Each point represents one run.

Figure 11 compares the feasibility probabilities predicted by RA-LSBO after 32 evaluations with the feasible region obtained from the analytical model. Each slice varies only wing aspect ratio and reference cruise speed about the best feasible design from a separate run. Probability increases from red to blue. Hatching marks the infeasible region above 47 kWh.

![Fig. 11 Analytical and predicted feasibility boundaries for three propulsion layouts after 32 evaluations.](Chapter-4/Feasibility-N32/RA-LSBO-N32-Layouts.png)

**Fig. 11** Analytical and predicted feasibility boundaries for three propulsion layouts after 32 evaluations.

On the three selected slices, red largely coincides with the hatching, and blue deepens toward the interior of the feasible region. The predicted 50% contour (dashed magenta) closely follows the actual boundary (solid black). Halfway through the evaluation budget, RA-LSBO can thus identify feasible high-speed designs close to the energy limit.

RA-LSBO estimates the remaining energy demand from completed evaluations and adds it to the overrun at termination. The estimated final overruns and the energy margins of feasible designs quantify deviations from the limit on opposite sides of the boundary. Energy observations from both completed and terminated evaluations thus help the risk surrogate identify the feasibility boundary.

### 4.1.1 优化算法的性能比较

如图 8(a) 所示，经过 32 次评价，RA-LSBO 的最优可行任务时间均值已低于 logCEI、GA 和随机搜索经过 64 次评价后的结果。至第 64 次评价，RA-LSBO 的均值降至 47.17 min，较 ArchSBO 和 CBOB 分别低 0.72% 和 1.30%，较 logCEI、GA 和随机搜索分别低 4.60%、5.26% 和 5.18%，在六种算法中最低。

![图 8(a)　最优可行任务时间均值的收敛曲线，阴影表示四分位区间](https://github.com/Luyi1235/RA-LSBO/blob/cce23e43ca04668e99d6dab5364c70938a95be42/results/r9-final/paper/visualizations/analytical-v04/external/01_Convergence.png?raw=true)

**图 8(a)**　最优可行任务时间均值的收敛曲线，阴影表示四分位区间

图 9 比较了六种算法达到各任务时间目标的效率。经过 32 次评价，RA-LSBO 的目标达标率为 65.7%，比排名第二的 ArchSBO 高 16.6 个百分点。至第 64 次评价，两者的达标率分别为 77.9% 和 74.4%，RA-LSBO 仍领先 3.5 个百分点。

目标达标率的差距在搜索前期就已显现。此时可供性能代理学习的任务时间观测较少，但提前中止的评价仍能为选点提供依据。RA-LSBO 将中止时的能耗超限量作为能量约束终值的下界，据此更新相关构型的风险预测。当候选设计缩短任务时间的潜力相近时，式（37）中的采集函数优先选择更有可能在能量预算内完成任务的设计，从而有助于更早达到更严格的任务时间目标。

![图 9　六种优化算法的目标达标率](https://github.com/Luyi1235/RA-LSBO/blob/cce23e43ca04668e99d6dab5364c70938a95be42/results/r9-final/paper/visualizations/analytical-v04/external/02_Target_Attainment.png?raw=true)

**图 9**　六种优化算法的目标达标率

如图 10 所示，经过 64 次评价，RA-LSBO 的最优可行任务时间标准差为 0.75 min，较其余五种算法低 40.5%–61.1%。RA-LSBO、ArchSBO 和 CBOB 的结果在任务时间较短的一侧有较多重叠，但 RA-LSBO 的分布右尾更短，说明其在多次独立运行中能更稳定地找到任务时间较短的可行设计。

这种稳定性与式（34）的加权方式有关。能耗超限风险高的方案权重较低，有助于避免搜索因连续中止而停滞。当能量约束满足概率为 50% 时，权重相对于该概率的增幅最大，有利于探索边界附近有望进一步缩短任务时间的高速方案。

![图 10　经过 64 次评价后最优可行任务时间的分布，每个散点对应一次独立运行](https://github.com/Luyi1235/RA-LSBO/blob/cce23e43ca04668e99d6dab5364c70938a95be42/results/r9-final/paper/visualizations/analytical-v04/external/03_Raincloud_N64.png?raw=true)

**图 10**　经过 64 次评价后最优可行任务时间的分布，每个散点对应一次独立运行

图 11 将 RA-LSBO 在第 32 次评价后预测的可行概率与解析模型确定的实际可行域进行对照。三个截面分别以三次独立运行所得的最优可行设计为基础，仅改变机翼展弦比与参考巡航速度。颜色由红到蓝表示预测可行概率由低到高，斜线阴影标示实际能耗超过 47 kWh 的不可行区域。

![图 11　32 次评价后三种推进布局下实际可行域边界与预测边界的比较](Chapter-4/Feasibility-N32/RA-LSBO-N32-Layouts.png)

**图 11**　32 次评价后三种推进布局下实际可行域边界与预测边界的比较

在所选的三个截面上，预测可行概率较低的红色区域与斜线阴影大体重合。在可行域内，距边界越远，蓝色通常越深，对应的预测可行概率越高。预测可行概率为 50% 的等值线（紫红色虚线）与实际边界（黑色实线）较为吻合。这表明，评价预算过半时，RA-LSBO 已能较准确地识别接近能量上限的高速可行设计。

RA-LSBO 依据完整评价估计剩余航段的能耗，并将其与中止时的超限量相加。估计的最终超限量与可行设计的能量裕度分别量化了边界两侧的能耗与上限之差。由此，风险代理可综合利用完整评价与中止评价提供的能耗信息，识别可行域边界。
