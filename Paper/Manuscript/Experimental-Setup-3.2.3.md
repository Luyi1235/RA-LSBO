### 3.2.3 Optimization Problems with Fixed and Variable Payloads

For a prescribed flight mission, the energy required to transport a given payload provides a measure of the aircraft’s energy efficiency. In Case A, the payload mass is fixed at 41 kg, and the objective is to minimize the total stored energy depletion over the mission, subject to the engineering constraints and the available battery energy specified in Section 3.2.2.

When the payload mass is treated as a design variable, minimizing energy consumption alone may favor lightly loaded aircraft. Increasing the payload, however, increases the lift required during flight and may cause the aircraft to exceed the available energy budget before completing the mission. To account for both payload capacity and energy consumption, Case B allows the payload mass to vary between 41 and 82 kg. For a prescribed mission range, the transport utility is defined as the payload mass transported per unit of stored energy consumed,

```math
U_{\mathrm{tr}}(\boldsymbol{x})=\frac{m_p}{E_{\mathrm{store}}(\boldsymbol{x})},
\tag{40}
```

where $m_p$ is the payload mass in kg and $E_{\mathrm{store}}$ is the total stored energy depletion in kWh, including internal battery losses.

Both cases follow the same flight mission and adopt a battery terminal energy limit of 47 kWh. Table X summarizes the two optimization problems.

**Table X** Optimization problems with fixed and variable payloads.

| Parameter | Case A | Case B |
| --- | --- | --- |
| Payload mass (kg) | 41 | 41–82 |
| Number of discrete design variables | 7 | 7 |
| Number of continuous design variables | 19 | 20 |
| Optimization objective | Minimize stored energy depletion | Maximize transport utility |

The two optimization problems differ in the relationship between objective improvement and the energy constraint. In Case A, reducing mission energy consumption generally facilitates satisfaction of the energy constraint. In Case B, an increase in payload may improve the transport utility despite an increase in energy consumption, potentially bringing the design closer to the energy constraint boundary. These two cases allow the performance of RA-LSBO to be evaluated under different relationships between performance improvement and the risk of early termination.

### 3.2.3 固定载荷与可变载荷下的优化问题

对于给定的飞行任务，运输相同载荷所需的能量可以反映飞行器的能源利用效率。Case A 将载荷质量固定为 41 kg，在满足第 3.2.2 节所述工程约束及可用电池能量限制的条件下，以最小化任务总储能消耗为优化目标。

当载荷质量作为设计变量时，单纯最小化能量消耗可能使优化偏向轻载方案。然而，增加载荷会提高飞行过程中所需的升力，并可能导致飞机在完成任务之前超出可用能量预算。为兼顾运载能力与能量消耗，Case B 将载荷质量的取值范围设为 41–82 kg。对于给定的任务航程，将单位储能消耗所能运输的载荷质量定义为运输效用，

```math
U_{\mathrm{tr}}(\boldsymbol{x})=\frac{m_p}{E_{\mathrm{store}}(\boldsymbol{x})},
\tag{40}
```

其中，$m_p$ 为载荷质量（kg），$E_{\mathrm{store}}$ 为包含电池内部损耗的任务总储能消耗（kWh）。

两种优化问题采用相同的飞行任务，电池端输出能量上限均为 47 kWh。具体优化问题设置见表 X。

**表 X** 固定载荷与可变载荷下的优化问题

| 参数 | Case A | Case B |
| --- | --- | --- |
| 载荷质量（kg） | 41 | 41–82 |
| 离散设计变量数量 | 7 | 7 |
| 连续设计变量数量 | 19 | 20 |
| 优化目标 | 最小化任务储能消耗 | 最大化运输效用 |

两种优化问题中，目标性能的改善与能量约束之间的关系有所不同。在 Case A 中，降低任务能耗通常有助于满足能量约束。在 Case B 中，增加载荷可能在提高运输效用的同时增加能量消耗，使设计方案更加接近能量约束边界。通过这两种优化问题，可以考察 RA-LSBO 在性能改进与评价中止风险呈现不同关联特征时的优化能力。
