### 4.2.3 Ablation Analysis

After 64 evaluations, the best feasible designs found by RA‑LSBO have the lowest mean stored energy consumption in Case A and the highest mean transport utility in Case B (Fig. 20). Relative to RA‑LSBO, excluding partial energy observations, removing cross-layout risk sharing, and removing process-risk weighting increase mean energy consumption in Case A by 1.05%, 2.21%, and 1.16%, respectively. In the same order, the three variants reduce mean transport utility in Case B by 0.70%, 2.33%, and 1.33%.

![Fig. 20 Mean best feasible objective values for RA‑LSBO and its ablation variants. Shading indicates the interquartile range across 20 runs.](Chapter-4/X57-Ablation/Fig20.png)

**Fig. 20** Mean best feasible objective values for RA‑LSBO and its ablation variants. Shading indicates the interquartile range across 20 runs.

In both cases, RA‑LSBO achieves a better mean best feasible objective value and a higher target attainment rate after 48 evaluations than any of the three variants achieves after 64 (Figs. 20 and 21). RA‑LSBO also has the largest area under the target attainment curve (AUC) in both cases. The variant without partial energy observations ranks second, trailing RA‑LSBO by 7.89 percentage points in Case A and 4.96 in Case B. Across the 20 runs, the standard deviation of the final best feasible objective value is smallest for RA‑LSBO in both cases (Table X).

![Fig. 21 Target attainment rates for RA‑LSBO and its ablation variants in the two X‑57 cases.](Chapter-4/X57-Ablation/Fig21.png)

**Fig. 21** Target attainment rates for RA‑LSBO and its ablation variants in the two X‑57 cases.

**Table X** Ablation results for the two X‑57 cases over 20 independent runs.

| Case | Method | Final best feasible<br>mean ± SD | Feasible<br>(%) | Attainment<br>AUC (%) | Brier<br>score |
| :---: | :--- | ---: | ---: | ---: | ---: |
| A | **RA‑LSBO** | **42.6204 ± 0.5498** | **80.4** | **60.36** | **0.0099** |
| A | w/o Censored Observations | 43.0684 ± 1.1219 | 67.1 | 52.47 | 0.1356 |
| A | w/o Cross-Layout Risk Sharing | 43.5616 ± 1.0736 | 73.8 | 45.61 | 0.0366 |
| A | w/o Process-Risk Weighting | 43.1131 ± 0.7825 | 79.6 | 51.89 | N/A |
| B | **RA‑LSBO** | **1.8199 ± 0.0365** | 84.0 | **47.82** | **0.0194** |
| B | w/o Censored Observations | 1.8073 ± 0.0443 | **85.1** | 42.87 | 0.0269 |
| B | w/o Cross-Layout Risk Sharing | 1.7776 ± 0.0488 | 77.7 | 31.18 | 0.0412 |
| B | w/o Process-Risk Weighting | 1.7957 ± 0.0518 | 82.0 | 38.16 | N/A |

The final objective is expressed in kWh for Case A and kg/kWh for Case B. Feasible fractions and Brier scores cover evaluations 9–64. Scores use the available predictions of energy constraint satisfaction and observed outcomes along each method’s own search trajectories. N/A indicates that process risk does not enter candidate selection.

Excluding partial energy observations raises the Brier score in both cases. The increase is larger in Case A, from 0.0099 to 0.1356. In this case, the feasible fraction falls from 80.4% to 67.1%, and the standard deviation of the minimum feasible energy consumption more than doubles. One reason for the lower feasible fraction is that the risk surrogate underestimates the probability of exceeding the energy limit for some candidate designs. Even when two evaluations terminate in the same mission segment, the cumulative energy delivered at the battery terminals may exceed the limit by different amounts. RA‑LSBO preserves this distinction by using each observed excess as a lower bound on the final overrun. Without these bounds, the optimizer may repeatedly select candidates similar to designs that have already exceeded the limit, leaving fewer opportunities to improve the best feasible solution.

Restricting risk prediction to individual branches more than doubles the Brier score and reduces the feasible fraction by over six percentage points in both cases. For a branch with no observations, the branch-specific term in Eq. (22) vanishes. RA‑LSBO can still use observations from related branches to assess the risk of exceeding the energy limit for different parameter combinations. Without sharing, the surrogate has to learn this relationship separately on each branch. With a fixed budget, these additional evaluations can delay the identification of high-performing feasible designs. As Fig. 21 shows, the gap in target attainment emerges early and persists through the final evaluation. The resulting AUC losses of 14.75 percentage points in Case A and 16.64 in Case B are the largest among the three ablations.

Removing process-risk weighting has little effect on the feasible fraction in either case, yet the attainment AUC falls by 8.47 percentage points in Case A and 9.66 in Case B. The standard deviation of the final best feasible objective value increases by about 42% in both cases. In Case B, a heavier payload may offer only a small gain in utility at a much higher risk of exceeding the energy limit. For designs with similar improvement potential, the feasibility weight in Eq. (37) can favor the lower-risk design. If the variant selects the heavier payload and the evaluation terminates early, the optimizer gains neither an improved solution nor a utility observation to guide subsequent payload choices. As Fig. 21(b) shows, the variant falls behind early and closes only part of the gap later.

### 4.2.3 消融实验分析

如图 20 所示，经过 64 次评价，RA‑LSBO 获得的最优可行设计在 Case A 中的平均任务储能消耗最低，在 Case B 中的平均运输效用最高。与 RA‑LSBO 相比，舍弃部分能耗观测、取消跨构型风险信息共享和取消过程风险加权使 Case A 的平均任务储能消耗分别增加 1.05%、2.21% 和 1.16%，使 Case B 的平均运输效用分别降低 0.70%、2.33% 和 1.33%。

![图 20　最优可行目标值均值的收敛曲线。阴影表示 20 次独立运行结果的四分位区间。](Chapter-4/X57-Ablation/Fig20.png)

**图 20**　最优可行目标值均值的收敛曲线。阴影表示 20 次独立运行结果的四分位区间。

在两个算例中，RA‑LSBO 经过 48 次评价后，最优可行目标值的均值和目标达标率均已优于三个消融变体经过 64 次评价取得的结果（图 20 和图 21）。RA‑LSBO 在两个算例中的目标达标率曲线下面积（AUC）均最大，舍弃部分能耗观测的变体均居第二。前者在 Case A 和 Case B 中的 AUC 分别比后者高出 7.89 和 4.96 个百分点。两案中，RA‑LSBO 在 20 次独立运行中所得最终最优可行目标值的标准差也均最小（表 X）。

![图 21　RA‑LSBO 及其消融变体在 X‑57 两个算例中的目标达标率曲线。](Chapter-4/X57-Ablation/Fig21.png)

**图 21**　RA‑LSBO 及其消融变体在 X‑57 两个算例中的目标达标率曲线。

**表 X**　X‑57 两个算例的消融实验结果（20 次独立运行）

| 算例 | 方法 | 最终目标值<br>均值 ± 标准差 | 可行设计<br>占比 (%) | 达标率<br>AUC (%) | Brier<br>评分 |
| :---: | :--- | ---: | ---: | ---: | ---: |
| A | **RA‑LSBO** | **42.6204 ± 0.5498** | **80.4** | **60.36** | **0.0099** |
| A | w/o Censored Observations | 43.0684 ± 1.1219 | 67.1 | 52.47 | 0.1356 |
| A | w/o Cross-Layout Risk Sharing | 43.5616 ± 1.0736 | 73.8 | 45.61 | 0.0366 |
| A | w/o Process-Risk Weighting | 43.1131 ± 0.7825 | 79.6 | 51.89 | N/A |
| B | **RA‑LSBO** | **1.8199 ± 0.0365** | 84.0 | **47.82** | **0.0194** |
| B | w/o Censored Observations | 1.8073 ± 0.0443 | **85.1** | 42.87 | 0.0269 |
| B | w/o Cross-Layout Risk Sharing | 1.7776 ± 0.0488 | 77.7 | 31.18 | 0.0412 |
| B | w/o Process-Risk Weighting | 1.7957 ± 0.0518 | 82.0 | 38.16 | N/A |

最终最优可行目标值的单位在 Case A 中为 kWh，在 Case B 中为 kg/kWh。可行设计占比和 Brier 评分按第 9–64 次评价统计。评分根据各方法自身搜索历程中能量约束满足概率的预测值与相应观测结果计算。过程风险预测不参与选点时，评分记为 N/A。

舍弃部分能耗观测后，两个算例的 Brier 评分均升高，其中 Case A 的增幅更大，由 0.0099 升至 0.1356。在 Case A 中，可行设计占比由 80.4% 降至 67.1%，最终最优可行设计的任务储能消耗标准差增至 RA‑LSBO 的两倍以上。可行设计占比下降的一个原因是，风险代理低估了部分候选设计的能量超限风险。即使两个设计在同一航段中止评价，其电池端累计输出能量超出规定上限的幅度也可能不同。RA‑LSBO 以中止时的超限量作为最终超限量的下界，从而保留了这一差异。若舍弃这些下界，优化算法可能反复选中与已超限设计相似的候选方案，减少在给定预算内改进当前最优可行解的机会。

仅在各构型分支内学习风险时，两个算例的 Brier 评分均增至 RA‑LSBO 的两倍以上，可行设计占比均下降超过 6 个百分点。当某一构型分支尚无观测时，式（22）中的分支项为零，RA‑LSBO 仍可利用相关分支的观测，判断不同参数组合的能量超限风险。取消信息共享后，风险代理需要在每个新分支内重新学习设计参数与能耗之间的关系。在不同分支内重复采样可能推迟算法达到给定性能目标的时间。如图 21 所示，该变体与 RA‑LSBO 的目标达标率差距在搜索前期便已出现，并持续至最后一次评价。Case A 和 Case B 的 AUC 分别下降 14.75 和 16.64 个百分点，降幅在三项消融中均最大。

取消过程风险加权后，该变体在两个算例中的可行设计占比均与 RA‑LSBO 接近，但 Case A 和 Case B 的目标达标率 AUC 分别下降 8.47 和 9.66 个百分点，最终最优可行目标值的标准差均增加约 42%。以 Case B 为例，增加载荷可能仅使运输效用略有提高，却大幅增加能量超限风险。当两个设计的运输效用改进潜力相近时，式（37）中的可行性权重可使能量超限风险较低的设计优先获得评价。取消过程风险加权后，若优先选中的增载方案触发评价中止，既无法改进当前最优可行解，也无法为后续载荷选择提供运输效用观测。图 21(b) 显示，该变体的目标达标率在搜索前期即落后于 RA‑LSBO，后期仅弥补了部分差距。
