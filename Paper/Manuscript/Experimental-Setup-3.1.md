## 3.1 Design Optimization of a Simplified Electric Aircraft

A simplified analytical model is developed for a light, battery-electric fixed-wing aircraft intended for short-range air transportation with short takeoff requirements. The aircraft features a trapezoidal wing and electrically driven propellers, with a maximum takeoff mass of approximately 1361 kg. The available battery energy is set to 47 kWh based on the specifications of the NASA X-57 (NASA 2026). Three types of propulsion layout are considered, including conventional twin-propeller propulsion, wingtip-mounted twin-propeller propulsion, and distributed electric propulsion along the wing leading edge, as illustrated in Fig. 6.

The number and spanwise positions of the propellers determine the portions of the wing and flaps exposed to the propeller slipstream. The increased local flow velocity over these surfaces enhances low-speed lift and can shorten the takeoff ground roll. Changes in the number and arrangement of the propellers also affect the propulsion system mass and nacelle drag, thereby influencing the energy required for cruise. The resulting trade-off between takeoff performance and cruise efficiency motivates the joint optimization of the propulsion layout, wing geometry, and operating parameters.

**[Insert Fig. 6 here]**

**Fig. 6** Propulsion layouts considered for the simplified electric aircraft. (a) Conventional twin-propeller propulsion. (b) Wingtip-mounted twin-propeller propulsion. (c) Distributed electric propulsion with six propellers.

### 3.1.1 Hierarchical Mixed-Variable Design Space

The combinations of airfoil, flap type, winglet configuration, and propulsion layout yield 150 distinct configurations for the simplified electric aircraft. Depending on the selected configuration, the number of active continuous design variables ranges from 9 to 12. Table X summarizes the design variables, their admissible values, and their activation conditions.

**Table X** Design variables and activation conditions for the simplified electric aircraft.

| Design variable | Type | Range / Options | Activation condition |
| --- | --- | --- | --- |
| Airfoil | Categorical | Five airfoil options | All configurations |
| Flap type | Categorical | None, Type I, Type II | All configurations |
| Winglets | Categorical | Absent, present | All configurations |
| Propulsion layout | Categorical | Conventional twin, wingtip twin, distributed leading-edge propulsion with 4, 6, or 8 propellers | All configurations |
| Wing aspect ratio | Continuous | 7.5–14.5 | All configurations |
| Wing area (m²) | Continuous | 10.2–17.8 | All configurations |
| Wing taper ratio | Continuous | 0.35–0.90 | All configurations |
| Thickness-to-chord ratio | Continuous | 0.09–0.16 | All configurations |
| Wing twist angle (°) | Continuous | −1 to 4 | All configurations |
| Propeller diameter scale factor | Continuous | 0.80–1.25 | All configurations |
| Total rated shaft power (kW) | Continuous | 100–140 | All configurations |
| Reference cruise speed (m/s) | Continuous | 46–76 | All configurations |
| Climb power fraction | Continuous | 0.80–1.00 | All configurations |
| Flap chord ratio | Continuous | 0.15–0.32 | Flaps installed |
| Winglet area ratio | Continuous | 0.03–0.12 | Winglets installed |
| Span fraction allocated to the propeller array | Continuous | 0.65–0.95 | Distributed propulsion |

### 3.1.2 Segmented Mission Model and Evaluation Termination Criterion

The aircraft is required to carry a payload of 160 kg over a distance of 100 statute miles (160.9 km) at a cruise altitude of 1500 m. For a prescribed range, increasing the cruise speed can shorten the mission time but may also increase the energy required to complete the mission. The objective is to minimize the total mission time, measured from the start of the takeoff ground roll to the end of the approach, subject to the available battery energy and aircraft performance constraints.

The mission comprises ten segments, including a takeoff ground roll, two climb segments, five cruise segments of equal horizontal distance, a descent, and an approach. A longitudinal point-mass model (Kim et al. 2022) is coupled with simplified aerodynamic, propulsion, and battery models to calculate the duration and energy consumption of each segment. The reference cruise speed is used to determine the shaft power required for steady level flight. The actual cruise speed is obtained by integrating the equations of motion under the available thrust and aerodynamic drag.

Candidate designs undergo preliminary engineering screening for geometric compatibility, takeoff mass, stall speed, takeoff performance, climb capability, and cruise power requirements. For designs satisfying these requirements, the optimization problem is formulated as

```math
\left\{
\begin{aligned}
\text{minimize}\quad
& T(\boldsymbol{x})=\sum_{k=1}^{K}\Delta t_k(\boldsymbol{x}) \\[6pt]
\text{with respect to}\quad
& \boldsymbol{x}\in\mathcal{X}_{\mathrm{eng}} \\[6pt]
\text{subject to}\quad
& g_E(\boldsymbol{x})=E_K(\boldsymbol{x})-B\leq 0,
\end{aligned}
\right.
\tag{39}
```

where $T$ denotes the total mission time, $K=10$ is the number of mission segments, and $\Delta t_k$ is the duration of the $k$th segment. The set $\mathcal{X}_{\mathrm{eng}}$ comprises the designs in the hierarchical mixed-variable design space defined in Section 3.1.1 that satisfy the preliminary engineering requirements. $E_K$ denotes the cumulative energy delivered at the battery terminals over the entire mission, and $B$ is the available battery energy.

The cumulative energy delivered by the battery is calculated by integrating the battery terminal power over time and is compared with the available energy at the end of each mission segment. If the energy limit is exceeded for the first time at the end of the final segment, both the mission time and total energy consumption are available, and the design is classified as infeasible. If the cumulative energy $E_k$ exceeds $B$ at the end of any preceding segment, the evaluation is terminated, leaving the total mission time and energy consumption unobserved. In the absence of energy recovery, $E_k$ constitutes a lower bound on the energy required to complete the mission. According to Eq. (13), the corresponding lower bound on the final energy constraint value is $\underline{g}_E=E_k-B$, which quantifies the minimum extent of constraint violation even when the mission time remains unknown.

## 3.1 简化电动飞机设计优化

针对具有短距起飞需求的短途航空运输任务，本文建立了一种轻型纯电动固定翼飞机的简化解析模型。该飞机采用梯形机翼和电动螺旋桨推进系统，最大起飞质量约为 1361 kg。参考 NASA X-57 的电池规格，将可用电池能量设为 47 kWh（NASA，2026）。考虑常规双发推进、翼尖双发推进及机翼前缘分布式电推进三类推进布局，如图 6 所示。

螺旋桨数量及其展向位置决定了螺旋桨滑流对机翼及襟翼的覆盖范围。滑流区域内局部气流速度的增加能够提高低速升力，缩短起飞滑跑距离。螺旋桨数量及布置方式的变化还会影响推进系统质量及短舱阻力，进而影响巡航所需的能量。由此产生的起飞性能与巡航效率之间的权衡，使得推进布局、机翼几何参数及运行参数需要进行联合优化。

**【图 6 占位】**

**图 6** 简化电动飞机的推进布局。（a）常规双发推进；（b）翼尖双发推进；（c）分布式电推进（以六桨布局为例）。

### 3.1.1 层级混合设计空间

简化电动飞机的翼型、襟翼类型、翼梢小翼及推进布局的不同组合形成了 150 个构型分支。根据所选构型的不同，有效连续设计变量的数量为 9 至 12 个。设计变量及其取值范围与激活条件见表 X。

**表 X** 简化电动飞机的设计变量及其激活条件

| 设计变量 | 类型 | 取值范围或选项 | 激活条件 |
| --- | --- | --- | --- |
| 翼型 | 类别型 | 5 种翼型 | 所有构型 |
| 襟翼类型 | 类别型 | 无襟翼、Ⅰ型、Ⅱ型 | 所有构型 |
| 翼梢小翼 | 类别型 | 无、有 | 所有构型 |
| 推进布局 | 类别型 | 常规双发、翼尖双发、前缘分布式推进（4、6 或 8 桨） | 所有构型 |
| 机翼展弦比 | 连续型 | 7.5–14.5 | 所有构型 |
| 机翼面积（m²） | 连续型 | 10.2–17.8 | 所有构型 |
| 机翼梢根比 | 连续型 | 0.35–0.90 | 所有构型 |
| 翼型相对厚度 | 连续型 | 0.09–0.16 | 所有构型 |
| 机翼扭转角（°） | 连续型 | −1 至 4 | 所有构型 |
| 螺旋桨直径缩放系数 | 连续型 | 0.80–1.25 | 所有构型 |
| 总额定轴功率（kW） | 连续型 | 100–140 | 所有构型 |
| 参考巡航速度（m/s） | 连续型 | 46–76 | 所有构型 |
| 爬升功率比例 | 连续型 | 0.80–1.00 | 所有构型 |
| 襟翼弦长比 | 连续型 | 0.15–0.32 | 配备襟翼 |
| 翼梢小翼面积比 | 连续型 | 0.03–0.12 | 配备翼梢小翼 |
| 推进器展向布置宽度比 | 连续型 | 0.65–0.95 | 分布式推进布局 |

### 3.1.2 分段任务模型与评价中止条件

飞行任务要求飞机运送 160 kg 载荷，完成航程为 100 英里（160.9 km）的运输任务，巡航高度为 1500 m。在给定航程下，提高巡航速度可以缩短任务时间，但也可能增加完成飞行任务所需的能量。以起飞滑跑开始至进近结束的任务总时间为优化目标，在满足可用电池能量及飞行器性能约束的条件下使其最小化。

飞行任务共划分为 10 个航段，包括起飞滑跑、两段爬升、五段等水平距离巡航、下降及进近。采用纵向质点模型（Kim 等，2022），结合简化的气动、推进及电池模型，计算各航段的用时与能耗。参考巡航速度用于确定飞机定常平飞所需的轴功率，实际巡航速度则通过对可用推力与气动阻力作用下的运动方程进行积分求得。

根据几何相容性、起飞质量、失速速度、起飞性能、爬升能力及巡航功率需求对候选设计进行工程预筛选。对于满足上述工程要求的设计，优化问题可表示为

```math
\left\{
\begin{aligned}
\text{minimize}\quad
& T(\boldsymbol{x})=\sum_{k=1}^{K}\Delta t_k(\boldsymbol{x}) \\[6pt]
\text{with respect to}\quad
& \boldsymbol{x}\in\mathcal{X}_{\mathrm{eng}} \\[6pt]
\text{subject to}\quad
& g_E(\boldsymbol{x})=E_K(\boldsymbol{x})-B\leq 0,
\end{aligned}
\right.
\tag{39}
```

其中，$T$ 为任务总时间，$K=10$ 为航段总数，$\Delta t_k$ 为第 $k$ 个航段的用时。$\mathcal{X}_{\mathrm{eng}}$ 表示第 3.1.1 节所定义的层级混合设计空间中满足工程预筛选要求的设计集合。$E_K$ 为整个飞行任务中电池端累计输出的能量，$B$ 为可用电池能量。

通过对电池端输出功率进行时间积分，得到电池端累计输出能量，并在每个航段结束时将其与可用电池能量进行比较。若在末航段结束时首次超过能量上限，则可获得任务总时间及总能耗，并将该设计判定为不可行设计。若在此前任一航段结束时累计输出能量 $E_k$ 超过 $B$，则中止评价，此时任务总时间与总能耗均未获得。在无能量回收的条件下，$E_k$ 构成完成整个飞行任务所需能量的下界。根据式（13），相应的能量约束终值下界为 $\underline{g}_E=E_k-B$。由此，即使尚未获得任务总时间，评价中止前的能量观测值仍可用于量化该设计的最小约束违反程度。

## References / 本节参考文献

1. NASA (2026). *X-57 Maxwell Overview*. NASA Armstrong Flight Research Center.
2. Kim D, Seth A, Liem RP (2022). Data-enhanced dynamic flight simulations for flight performance analysis. *Aerospace Science and Technology*, 121, 107357.

---

[本节中英文 Word 版](RA-LSBO-3.1.docx)
