### 4.1.2 Ablation Analysis

After 64 evaluations, RA-LSBO achieves the lowest mean best feasible mission time (47.17 min, Fig. 12). Relative to RA-LSBO, the mean increases by 7.05% when the risk surrogate uses only completed evaluations, by 0.30% without cross-layout risk sharing, and by 4.57% without process-risk weighting.

![Fig. 12 Mean best feasible mission time during optimization. Shading denotes the interquartile range.](Chapter-4/Analytical-Ablation/Fig12.png)

**Fig. 12** Mean best feasible mission time during optimization. Shading denotes the interquartile range.

Training the risk surrogate on completed evaluations alone slows convergence early in the search. Among designs that exceed the energy limit, only those that do so for the first time in the final segment yield a complete energy record. For evaluations that terminate earlier, RA-LSBO adds the estimated energy demand of the remaining segments to the observed overrun to estimate the final violation, as in Eq. (15). Omitting these observations can lead the surrogate to overestimate the feasibility of similar high-speed designs.

Late in the search, the convergence curve for the variant without cross-layout risk sharing approaches that of RA-LSBO. As observations accumulate in a branch, the variant can use data from that branch alone to estimate how the risk of exceeding the energy limit varies with the active design variables. Combining these estimates with mission time predictions helps identify feasible designs with shorter mission times.

Convergence slows in the later stages without process-risk weighting because the probability of satisfying the energy constraint no longer affects the acquisition value in Eq. (37). Among designs with similar potential to shorten the mission, the algorithm then has no preference for the one less likely to exceed the energy limit.

Among the three methods that use process risk to guide selection, RA-LSBO has the lowest Brier score on the common holdout set (Fig. 13), indicating the most accurate feasibility predictions. It also selects the highest proportion of feasible designs after initialization. The variant without cross-layout risk sharing ranks second on all three optimization metrics. Compared with this variant, RA-LSBO achieves a 2.96% higher target attainment AUC and an 18.29% lower standard deviation of the final best feasible mission time, indicating faster target attainment and more consistent results across runs.

![Fig. 13 Ablation results for the analytical electric aircraft example. In (d), N/A indicates that the Brier score cannot explain candidate selection because risk predictions do not enter the ranking.](Chapter-4/Analytical-Ablation/Fig13.png)

**Fig. 13** Ablation results for the analytical electric aircraft example. In (d), N/A indicates that the Brier score cannot explain candidate selection because risk predictions do not enter the ranking.

Using partial observations in addition to completed evaluations reduces the Brier score by 76.58% and increases the target attainment AUC by 49.91%, indicating more accurate feasibility predictions and a more efficient search. For evaluations interrupted at the end of the same segment, RA-LSBO adds the estimated remaining energy demand to each observed overrun. The regression targets thus preserve differences in overrun magnitude, helping RA-LSBO avoid repeated sampling in high-risk regions. More feasible designs per run offer more opportunities for improvement and reduce variability in final mission times.

Compared with learning risk separately in each branch, cross-layout risk sharing reduces the Brier score by 37.30% and increases the feasible fraction by 16.23%. A budget of 64 evaluations cannot cover all 150 branches. The hierarchical kernel lets RA-LSBO use data from related configurations to estimate how energy demand varies with cruise speed in an unsampled branch. It can thus favor candidates more likely to be feasible from the first evaluation in that branch.

Without process-risk weighting, a short predicted mission time can give a high-speed design priority despite a high risk of exceeding the energy limit. More evaluations therefore terminate early, and the feasible fraction falls by 84.45% relative to RA-LSBO. They count against the budget but yield no mission time for updating the performance surrogate. This leaves fewer opportunities to find feasible designs with shorter mission times, and the attainment AUC falls by 15.40%. The final result depends more heavily on the few feasible designs found in each run, and its standard deviation rises by 91.27%.

### 4.1.2 消融实验分析

如图 12 所示，经过 64 次评价，RA-LSBO 的最优可行任务时间均值最低，为 47.17 min。以 RA-LSBO 为基准，仅利用完整评价训练风险代理时，该均值增加了 7.05%。取消跨构型风险信息共享和取消过程风险加权后，该均值分别增加了 0.30% 和 4.57%。

![图 12　最优可行任务时间均值的收敛曲线，阴影表示四分位区间。](Chapter-4/Analytical-Ablation/Fig12.png)

**图 12**　最优可行任务时间均值的收敛曲线，阴影表示四分位区间。

仅利用完整评价训练风险代理时，最优可行任务时间均值在搜索初期下降较慢。能耗超限的设计只有在末航段首次超限时才能提供完整记录。若评价提前中止，RA-LSBO 根据式（15）将中止时的超限量与剩余航段的估计能耗相加，得到最终超限量的估计值。若舍弃这些观测，风险代理可能高估相似高速方案的可行概率。

搜索后期，取消跨构型风险信息共享的变体与 RA-LSBO 的收敛曲线逐渐接近。随着同一构型分支内观测样本的积累，该变体仅凭分支内的数据也能逐步辨别不同设计参数组合的能耗超限风险。结合性能代理对任务时间的预测，该变体仍有机会找到任务时间较短的可行设计。

取消过程风险加权后，收敛曲线在搜索后期趋于平缓。这是由于能量约束满足概率不再影响式（37）中的采集函数值。当多个候选设计缩短任务时间的潜力相近时，该变体便无法优先选择能耗超限风险较低的设计。

如图 13 所示，在利用过程风险指导选点的三种方法中，RA-LSBO 在共同留出集上的 Brier 评分最低，表明其可行概率预测最为准确。RA-LSBO 在初始化后的可行设计占比也最高。取消跨构型风险信息共享的变体在三项优化指标上均位列第二。与该变体相比，RA-LSBO 的目标达标率曲线下面积（AUC）提高了 2.96%，最终最优可行任务时间的标准差降低了 18.29%，表明 RA-LSBO 总体上能更早达到给定的任务时间目标，且各次运行的优化结果更加稳定。

![图 13　简化电动飞机解析算例的消融实验结果。取消过程风险加权后，风险预测不参与候选设计排序，故 Brier 评分无法反映该项消融对选点的影响，在（d）中记为 N/A。](Chapter-4/Analytical-Ablation/Fig13.png)

**图 13**　简化电动飞机解析算例的消融实验结果。取消过程风险加权后，风险预测不参与候选设计排序，故 Brier 评分无法反映该项消融对选点的影响，在（d）中记为 N/A。

与仅利用完整评价训练风险代理的变体相比，RA-LSBO 的 Brier 评分降低了 76.58%，目标达标率 AUC 提高了 49.91%，表明利用部分观测提高了可行概率的预测精度和搜索效率。对于在同一航段结束时中止评价的设计，RA-LSBO 将各自的能耗超限量与剩余能耗估计值相加。由此，风险代理的回归目标保留了不同设计之间的超限程度差异，有助于减少在高风险区域的重复评价。每次运行获得的可行设计增多，改进当前最优解的机会随之增加，最终任务时间的波动减小。

与仅在分支内学习风险的变体相比，跨构型风险信息共享使 Brier 评分降低了 37.30%，可行设计占比相对提高了 16.23%。64 次评价无法覆盖全部 150 个构型分支。对于尚未采样的分支，RA-LSBO 通过层级核函数利用相关构型的观测信息，估计能耗随巡航速度的变化规律，从而在首次选点时优先考虑更可能满足能量约束的设计。

取消过程风险加权后，算法可能因预测任务时间较短而优先选择能耗超限风险较高的高速方案。与 RA-LSBO 相比，该变体因能耗超限而提前中止的评价更多，可行设计占比相应降低了 84.45%。中止评价计入预算，却无法为性能代理提供任务时间观测。算法因而更难找到任务时间更短的可行设计，目标达标率 AUC 降低了 15.40%。各次运行的结果更依赖少数可行设计，最终最优可行任务时间的标准差增加了 91.27%。
