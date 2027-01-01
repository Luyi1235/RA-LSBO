### 3.2.2 Segmentwise Multidisciplinary Analysis and Early Termination Criteria

The Research Community Aerospace Interdisciplinary Design Environment (RCAIDE) is used to evaluate each candidate design (Clarke et al. 2026). The wing mass correlation of Torenbeek (1982) is calibrated to the wing mass of the reference configuration. Wing mass and takeoff mass are then updated iteratively to account for changes in wing geometry, payload, and installed propulsion system mass.

For a given propeller diameter, rotational speed, and design thrust, RCAIDE determines the radial chord and twist distributions for the selected blade count (Adkins and Liebeck 1994). Blade element momentum theory provides the thrust, torque, and induced velocities at each operating point.

Atmospheric properties at each flight altitude are obtained from the U.S. Standard Atmosphere, 1976. RCAIDE computes lift and induced drag using the vortex lattice method and combines the individual drag components to obtain the total aircraft drag. To account for propeller slipstream effects, the axial velocity induced by the propellers is superimposed on the local inflow over the wing (Nederlof et al. 2025). At a given flight condition, the difference in lift coefficient between the solutions with and without slipstream gives the lift coefficient increment. Under the planar lifting-line approximation, the spanwise circulation distribution for each solution is expanded in a Fourier sine series (Taylor and Hunsaker 2021). The induced drag coefficient is estimated from the Fourier coefficients for each solution, and the difference gives the slipstream correction. In layout III, the auxiliary propellers augment lift at low speeds, allowing a smaller wing area to be used for improved cruise efficiency.

For the prescribed flight conditions in each segment, the longitudinal equations of motion are solved for the aircraft pitch angle and the throttle setting of the main propulsion system. The electric motor and speed controller models relate propeller torque and rotational speed to the power drawn from the battery. A quasi-steady battery model represents the open-circuit voltage and internal resistance as functions of the state of charge at 20 °C (Chin et al. 2019). Integrating the battery terminal power over time gives the energy delivered to the aircraft. The decrease in stored energy also includes resistive losses within the battery.

Candidates are screened for wingspan, propeller clearance, and wing geometry before the mission analysis. Further constraints are imposed on wing root bending, low-speed performance, final battery state of charge, cell discharge current, and pack voltage.

At the end of each segment, the cumulative energy delivered at the battery terminals $E_k$ is compared with the available energy $B$ of 47 kWh. If the limit is exceeded before the final segment, the evaluation terminates and the total stored energy depletion remains unobserved. In the absence of energy recovery, the excess $E_k-B$ provides a lower bound on the final energy constraint value. If the limit is first exceeded at the end of the final segment, the objective value is available and the design is classified as infeasible.

### 3.2.2 分段多学科分析与评价中止条件

采用多学科分析平台 RCAIDE（Clarke 等，2026）评价各候选设计。以基准构型的机翼质量标定 Torenbeek（1982）的机翼质量估算关系式，并根据机翼几何参数、载荷及推进系统安装质量的变化，迭代计算机翼质量与起飞质量。

给定螺旋桨直径、转速和设计推力，RCAIDE 根据所选桨叶数确定桨叶弦长与扭转角的径向分布（Adkins 和 Liebeck，1994）。随后采用叶素动量理论计算各工况下的螺旋桨推力、扭矩及诱导速度。

采用 1976 年美国标准大气模型确定各飞行高度下的大气参数。RCAIDE 采用涡格法计算升力与诱导阻力，并将各阻力分量相加得到全机阻力。为考虑螺旋桨滑流的影响，将螺旋桨产生的轴向诱导速度叠加到机翼局部来流上（Nederlof 等，2025）。在相同飞行条件下，分别计算有、无滑流作用时的升力系数，由两者之差得到升力系数增量。在平面升力线近似下，将两种状态下的展向环量分布分别展开为傅里叶正弦级数（Taylor 和 Hunsaker，2021）。根据两组傅里叶系数分别估算诱导阻力系数，并取两者之差作为滑流修正量。布局Ⅲ采用辅助增升螺旋桨改善低速性能，使飞机能够采用巡航效率更高的小面积机翼。

根据各航段规定的飞行条件，求解飞机纵向运动方程，确定俯仰角和主推进系统的油门设定。根据螺旋桨扭矩和转速，通过电机与电子调速器模型求取电池端输出功率。准稳态电池模型采用 20 °C 下开路电压和内阻随荷电状态变化的关系（Chin 等，2019）。对电池端输出功率进行时间积分，得到电池向飞机提供的电能。电池储能消耗还包括电池内阻产生的能量损失。

任务分析前，依据翼展、桨盘净间距及机翼几何参数对候选设计进行预筛选。其余工程约束涉及翼根弯矩、低速性能、电池末端荷电状态、单体电池放电电流及电池组电压。

在每个航段结束时，将电池端累计输出能量 $E_k$ 与可用能量 $B$（47 kWh）进行比较。若在最后一个航段之前超限，则中止评价，此时尚无法获得任务总储能消耗。由于任务中未考虑能量回收，超限量 $E_k-B$ 给出了能量约束终值的下界。若在最后一个航段结束时首次超限，则仍可获得目标值，该设计判为不可行。
