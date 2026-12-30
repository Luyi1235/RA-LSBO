# §4.1 简化电动飞机的任务时间优化结果 · 可行域边界预测

[双语 Word 稿](RA-LSBO-N32-Feasibility.docx) · [合图 PDF](RA-LSBO-N32-Layouts.pdf) · [合图 PNG](RA-LSBO-N32-Layouts.png) · [三页独立子图 PDF](RA-LSBO-N32-Panels.pdf)

![三种推进布局下的实际可行域边界与预测可行概率 50% 等值线](RA-LSBO-N32-Layouts.png)

## English

To assess the ability of RA-LSBO to identify feasibility boundaries, two-dimensional slices of the design space were constructed based on the best feasible designs obtained after 32 evaluations in three independent optimization runs. For each design, the wing aspect ratio and reference cruise speed were varied while the discrete configuration and the remaining continuous design variables were held fixed. The analytical aircraft model was used to determine the feasibility of each grid point, and the corresponding risk surrogate predicted its probability of feasibility. As shown in Fig. X, the predicted 50% probability contours closely follow the actual feasibility boundaries for the three selected configurations. This agreement indicates that the risk surrogate can accurately identify the feasibility boundaries on these design slices and distinguish the relative risks of constraint violation across them.

**Fig. X. Comparison of analytical and predicted feasibility boundaries for three propulsion layouts after 32 evaluations.**

## 中文

为考察 RA-LSBO 对可行域边界的识别能力，分别以三次独立优化运行中经过 32 次评价获得的最优可行设计为基础，构建二维设计空间截面。对于每个设计，固定其离散构型及其余连续设计变量，仅改变机翼展弦比与参考巡航速度。利用飞行器解析模型确定各网格点的实际可行性，并通过相应的风险代理模型预测其可行概率。如图 X 所示，在所选的三种构型下，预测可行概率为 50% 的等值线与实际可行域边界较为吻合，表明风险代理模型能够较为准确地识别这些设计截面上的可行域边界，并合理区分边界两侧设计的约束违反风险。

**图 X. 32 次评价后三种推进布局下实际可行域边界与预测边界的比较。**

## 子图题

| 子图 | English | 中文 |
| --- | --- | --- |
| (a) | Conventional twin-engine layout | 常规双发推进布局 |
| (b) | Eight distributed propellers | 八桨分布式推进布局 |
| (c) | Four distributed propellers | 四桨分布式推进布局 |

<details>
<summary>选图与排版记录（正文和图题之外）</summary>

- 简化电动飞机解析算例 v0.4，完整 RA-LSBO。每次运行均以第 32 次评价结束时已获得的最短任务时间可行解确定截面。各截面的固定设计变量取值可以不同。网格仅用于检验预测结果。
- 在通过工程预筛的网格点上，按预测可行概率至少为 50% 确定预测可行域。比较预测可行域与解析可行域的交并比，从 20 次运行中选取交并比最高的三个截面，按 (a) 至 (c) 分别为 95.77%、93.20% 和 92.81%。20 个截面的交并比均值为 77.66%，样本标准差为 11.67 个百分点。这三张图展示所选截面上的边界拟合情况。
- 底色表示预测可行概率，斜线标示超出能量预算的区域，实线表示解析模型给出的 47 kWh 边界，紫红色虚线表示 50% 预测可行概率等值线。三个子图纵轴均为 46–66 m/s，横轴起点依次为 7.5、8.5 和 10。
- 合稿时将正文引用和总图题中的 Fig. X 或图 X 同步替换为最终图号。

</details>
