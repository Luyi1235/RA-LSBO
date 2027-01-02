### 4.2.2 Performance Comparison of Optimization Algorithms

In both cases, the mean best feasible objective value obtained by RA‑LSBO after 32 evaluations surpasses the values obtained by CBOB, logCEI, GA, and random search after 64 evaluations (Fig. 15). At the full budget of 64 evaluations, RA‑LSBO achieves the lowest mean energy consumption in Case A (42.62 kWh, 0.33% and 5.13% below the means for ArchSBO and CBOB, respectively) and the highest mean transport utility in Case B (1.8199 kg/kWh, 1.34% and 3.43% above the respective means).

![Fig. 15 Mean best feasible objective values over 20 runs. Shading indicates the interquartile range.](Chapter-4/X57-Comparison/Fig15.png)

**Fig. 15** Mean best feasible objective values over 20 runs. Shading indicates the interquartile range.

In Case A, most of the best feasible designs found by RA‑LSBO consume 42–43 kWh. The distribution has a shorter tail toward higher energy consumption than that of ArchSBO (Fig. 16a). Early termination leaves the total mission energy consumption unknown. By assigning less weight to candidates at high risk of termination, RA‑LSBO can obtain more observations of total energy consumption within the same budget. These observations help the performance surrogate identify lower-energy alternatives even in runs that start with relatively inefficient designs.

In Case B, RA‑LSBO achieves the highest mean transport utility, with a standard deviation of 0.0365 kg/kWh (Fig. 16b). Only ArchSBO has a smaller standard deviation (0.0155 kg/kWh). Increasing payload improves transport utility if the percentage increase in payload exceeds that in energy consumption. Such a design may also be more likely to exceed the energy limit. By assessing utility and energy risk separately, RA‑LSBO can give priority to a design carrying a heavier payload when its greater potential for improvement offsets its lower feasibility weight.

![Fig. 16 Distributions of the best feasible objective values after 64 evaluations. Each point represents one run.](Chapter-4/X57-Comparison/Fig16.png)

**Fig. 16** Distributions of the best feasible objective values after 64 evaluations. Each point represents one run.

After eight initial evaluations, RA‑LSBO and GA achieve substantially higher feasible fractions than the other four algorithms over the remaining 56 evaluations (Fig. 18). The respective fractions are 80.4% and 78.6% in Case A and 84.0% and 84.5% in Case B. RA‑LSBO records the fewest energy-related terminations and improves the best feasible objective value most often (Fig. 17), averaging 25.85 improvements per run in Case A and 27.70 in Case B. Each of the other algorithms averages fewer than 10 in both cases.

![Fig. 17 Evaluation histories. Each row represents one run. Dots mark the first feasible design and subsequent improvements. Green cells indicate the final best feasible designs.](Chapter-4/X57-Comparison/Fig17.png)

**Fig. 17** Evaluation histories. Each row represents one run. Dots mark the first feasible design and subsequent improvements. Green cells indicate the final best feasible designs.

![Fig. 18 Feasible fraction after initialization and best feasible performance at evaluation 64. Large symbols and error bars indicate means and sample standard deviations.](Chapter-4/X57-Comparison/Fig18.png)

**Fig. 18** Feasible fraction after initialization and best feasible performance at evaluation 64. Large symbols and error bars indicate means and sample standard deviations.

The feasible fraction for RA‑LSBO exceeds that for ArchSBO, its closest competitor in final performance, by 50.4 percentage points in Case A and 33.0 in Case B (Fig. 18). This difference primarily reflects fewer energy-related terminations in Case A and fewer completed evaluations of infeasible designs in Case B (Fig. 17). Through the hierarchical kernel, RA‑LSBO uses partial energy observations from related configurations to assess the risk of exceeding the energy limit. Even when an evaluation is likely to finish, a high risk of violating other engineering constraints reduces the candidate’s feasibility weight.

RA‑LSBO and GA obtain similar fractions of feasible designs, yet RA‑LSBO improves the best feasible objective value more often (Fig. 17). Each improvement sets a new reference value in Eq. (36). Among candidates with similar feasibility weights, Eq. (37) then favors those with greater potential to further reduce energy consumption in Case A or increase transport utility in Case B.

Figures 19(a1) and 19(b1) show how mission performance varies with wing aspect ratio and stall-speed margin. The surfaces represent local means estimated by Gaussian kernel smoothing using only feasible designs sampled by the five comparison algorithms after initialization. At a given aspect ratio in the upper part of the range, mean energy consumption in Case A generally decreases and mean transport utility in Case B increases as the stall speed approaches the limit of 31.4 m/s.

![Fig. 19 (a) Case A](Chapter-4/X57-Comparison/Fig19a.png)

![Fig. 19 (b) Case B](Chapter-4/X57-Comparison/Fig19b.png)

**Fig. 19** Mission performance near the stall-speed limit. Panels (a1) and (b1) show empirical means for Cases A and B. Panels (a2) and (b2) show the best feasible design from each run of the six algorithms.

The trade-off between cruise efficiency and low-speed performance described in Section 3.2 helps explain this trend. In Case A, reducing wing area can lower skin friction drag in cruise. In Case B, increasing payload can improve transport utility. Both changes can increase wing loading, raising the stall speed at a given air density and maximum lift coefficient. A search that favors large stall-speed margins may therefore overlook efficient designs that meet the prescribed limit.

The best feasible designs found by RA‑LSBO cluster near the stall-speed limit in the low-energy region of Case A and the high-utility region of Case B (Figs. 19(a2) and 19(b2)). Together with the evaluation histories in Fig. 17, these results indicate that RA‑LSBO can limit energy-related terminations while selecting promising designs near the predicted feasibility boundary.

### 4.2.2 优化算法的性能比较

如图 15 所示，在两个算例中，RA‑LSBO 经过 32 次评价获得的最优可行目标值的均值已优于 CBOB、logCEI、GA 和随机搜索经过 64 次评价取得的结果。评价预算同为 64 次时，RA‑LSBO 在 Case A 中的平均任务储能消耗最低（42.62 kWh），较 ArchSBO 和 CBOB 分别降低 0.33% 和 5.13%，在 Case B 中的平均运输效用最高（1.8199 kg/kWh），较两者分别提高 1.34% 和 3.43%。

![图 15　最优可行目标值均值的收敛曲线。阴影表示 20 次独立运行结果的四分位区间。](Chapter-4/X57-Comparison/Fig15.png)

**图 15**　最优可行目标值均值的收敛曲线。阴影表示 20 次独立运行结果的四分位区间。

Case A 中，RA‑LSBO 获得的最优可行设计的任务储能消耗主要集中在 42–43 kWh，分布向高能耗一侧延伸的尾部较 ArchSBO 短（图 16(a)）。评价提前中止时，任务总储能消耗尚不可知。RA‑LSBO 赋予中止风险较高的设计较低的选点权重，使性能代理在相同评价预算下能够利用更多完整的能耗观测。即使初始设计的能耗较高，这些观测也有助于性能代理识别能耗更低的设计。

Case B 中，RA‑LSBO 的平均运输效用最高，标准差为 0.0365 kg/kWh，仅高于 ArchSBO 的 0.0155 kg/kWh（图 16(b)）。当载荷的相对增幅大于能耗的相对增幅时，增载可提高运输效用，但也可能增大能量超限风险。RA‑LSBO 通过性能代理估计运输效用的改进潜力，通过风险代理评估能量超限风险。因此，即使增载使可行性权重有所下降，载荷较大的设计仍可能凭借更大的运输效用改进潜力获得更高的采集函数值。

![图 16　经过 64 次评价获得的最优可行目标值分布。每个散点代表一次独立运行。](Chapter-4/X57-Comparison/Fig16.png)

**图 16**　经过 64 次评价获得的最优可行目标值分布。每个散点代表一次独立运行。

在 8 次初始评价后的 56 次评价中，RA‑LSBO 和 GA 的可行设计占比在两个算例中均明显高于其余四种算法（图 18）。两者在 Case A 中的可行设计占比分别为 80.4% 和 78.6%，在 Case B 中分别为 84.0% 和 84.5%。如图 17 所示，RA‑LSBO 在两个算例中因能量超限而提前中止的评价最少，更新最优可行解的次数最多，平均每次运行分别更新 25.85 次和 27.70 次，其余五种算法均不足 10 次。

![图 17　各算法的评价历程。每行对应一次独立运行。黑点表示首次获得可行解或更新当前最优可行解，绿色方格标示最终最优可行设计。](Chapter-4/X57-Comparison/Fig17.png)

**图 17**　各算法的评价历程。每行对应一次独立运行。黑点表示首次获得可行解或更新当前最优可行解，绿色方格标示最终最优可行设计。

![图 18　可行设计占比与最终最优可行目标值。大符号和误差线表示均值与样本标准差。](Chapter-4/X57-Comparison/Fig18.png)

**图 18**　可行设计占比与最终最优可行目标值。大符号和误差线表示均值与样本标准差。

在五种对比算法中，ArchSBO 的最终优化结果与 RA‑LSBO 最为接近，但 RA‑LSBO 在 Case A 和 Case B 中的可行设计占比仍分别高出 50.4 和 33.0 个百分点（图 18）。如图 17 所示，两种算法的差异在 Case A 中主要体现在因能量超限而中止的评价次数上，在 Case B 中则主要体现在完成评价后仍不可行的设计数量上。借助层级核函数，RA‑LSBO 可利用相关构型在评价中止前的能耗观测，估计候选设计的能量超限风险。即使评价很可能完成，若候选设计违反其他工程约束的风险较高，其可行性权重仍会降低。

RA‑LSBO 与 GA 的可行设计占比接近，但 RA‑LSBO 更频繁地更新最优可行解（图 17）。每次更新后，RA‑LSBO 都以新的最优可行目标值为基准，按式（36）重新估计候选设计的改进潜力。在可行性权重相近的候选设计中，式（37）优先考虑有望在 Case A 中进一步降低能耗或在 Case B 中进一步提高运输效用的设计。

图 19(a1) 和 (b1) 给出了不同机翼展弦比和失速速度裕度下的任务性能。两个曲面均采用高斯核平滑估计局部均值，样本仅取自其余五种算法在初始化后获得的可行设计。在大展弦比区域内，比较展弦比相近的设计可以发现，随着失速速度接近 31.4 m/s 的上限，Case A 的平均任务储能消耗总体降低，Case B 的平均运输效用总体提高。

![图 19 (a) Case A](Chapter-4/X57-Comparison/Fig19a.png)

![图 19 (b) Case B](Chapter-4/X57-Comparison/Fig19b.png)

**图 19**　失速速度上限附近的任务性能。（a1）和（b1）为两案的经验均值曲面，（a2）和（b2）为六种算法各次运行获得的最优可行设计。

这一趋势与第 3.2 节所述的巡航效率和低速性能之间的权衡有关。在 Case A 中，减小机翼面积有利于降低巡航时的机翼摩擦阻力。在 Case B 中，增加载荷有可能提高运输效用。减小机翼面积和增加载荷均可能增大翼载荷。在空气密度和最大升力系数相同的条件下，翼载荷越大，失速速度越高。因此，若选点过于偏向失速速度裕度较大的区域，便可能错过满足失速速度限制且任务性能更优的设计。

图 19(a2) 和 (b2) 中，RA‑LSBO 获得的最优可行设计主要集中在失速速度上限附近，分别对应 Case A 的低能耗区和 Case B 的高运输效用区。结合图 17 的评价历程可见，RA‑LSBO 既能减少因能量超限而提前中止的评价，也能选中接近预测可行域边界且具有较大性能改进潜力的设计。
