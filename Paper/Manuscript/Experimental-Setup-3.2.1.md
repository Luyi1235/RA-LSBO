## 3.2 Multidisciplinary Design Optimization of the NASA X-57

The NASA X-57 Maxwell Mod II serves as the reference configuration for the multidisciplinary design optimization of the wing and electric propulsion system. Reducing the wing area can lower skin friction drag in cruise. At a given aircraft weight and air density, however, a smaller wing requires a higher maximum lift coefficient to meet the same stall speed limit. Distributed electric propulsion can augment low-speed lift by increasing the local flow velocity over the wing sections exposed to the propeller slipstreams (NASA 2026).

The wingspan and clearance requirements constrain the number and diameter of propellers that can be installed along the leading edge. In turn, the propeller diameters and spanwise positions determine how much of the wing is exposed to the slipstreams. The wing geometry, propulsion layout, and propulsion system operating parameters are therefore optimized jointly for a prescribed mission under different payload requirements.

### 3.2.1 Hierarchical Mixed-Variable Design Space

The choice of propulsion layout determines which propeller design variables are active (Fig. 7). In layout I, the diameter and rotational speed of the two wingtip propellers are optimized. In layout II, the main propellers are distributed along the wing leading edge, and the design variables include their number, diameter scale factor, and spanwise coverage. Layout III retains the wingtip propellers of layout I and introduces additional geometric and operating parameters for the auxiliary high-lift propellers. The winglet length-to-semispan ratio and cant angle are active only when winglets are present. Table X lists the design variables, their overall ranges, and activation conditions.

![Fig. 7](Chapter-3/Propulsion-Layouts/Fig7.svg)

**Fig. 7** Propulsion layouts considered for the X-57. (a) Layout I, wingtip propulsion. (b) Layout II, leading-edge distributed propulsion (eight main propellers shown). (c) Layout III, wingtip propulsion combined with auxiliary high-lift propellers (eight high-lift propellers shown).

**Table X** Design variables and activation conditions for the X-57

| Design variable | Type | Range / Options | Activation condition |
| --- | --- | --- | --- |
| Propulsion layout | Categorical | I, II, III | All configurations |
| Wing airfoil | Categorical | Five airfoilsᵃ | All configurations |
| Winglets | Categorical | Absent, present | All configurations |
| Blades per main propeller | Ordinal | 2, 3, 4, 5 | All configurations |
| Number of distributed main propellers | Ordinal | 2, 4, 6, 8, 10, 12 | Layout II |
| Number of high-lift propellers | Ordinal | 4, 8, 12 | Layout III |
| Blades per high-lift propeller | Ordinal | 4, 5 | Layout III |
| Wing aspect ratio | Continuous | 7.5–13.5 | All configurations |
| Wing area (m²) | Continuous | 9–17 | All configurations |
| Quarter-chord sweep angle (°) | Continuous | 0–4 | All configurations |
| Wing taper ratio | Continuous | 0.35–0.85 | All configurations |
| Root twist angle (°) | Continuous | 2.0–4.5 | All configurations |
| Tip twist angle (°) | Continuous | −2.2 to 1.5 | All configurations |
| Dihedral angle (°) | Continuous | 0.2–3.5 | All configurations |
| Normalized chord reduction at the wing kink | Continuous | 0.32–0.76 | All configurations |
| Wingtip propeller diameter (m) | Continuous | 1.41–1.90 | Layouts I and III |
| Wingtip propeller rotational speed (rpm) | Continuous | 2350–2900 | Layouts I and III |
| Span fraction of the main propeller array | Continuous | 0.38–0.78 | Layout II |
| Main propeller diameter scale factor | Continuous | 0.82–1.15 | Layout II |
| Winglet length-to-semispan ratio | Continuous | 0.04–0.12 | Winglets present |
| Winglet cant angle (°) | Continuous | 45–80 | Winglets present |
| High-lift propeller diameter (m) | Continuous | 0.45–0.69 | Layout III |
| Span fraction of the high-lift propeller array | Continuous | 0.70–1.00 | Layout III |
| High-lift propeller rotational speed (rpm) | Continuous | 4500–5900 | Layout III |
| Auxiliary motor voltage fraction at departure | Continuous | 0.82–1.00 | Layout III |
| Auxiliary motor voltage fraction in initial climb | Continuous | 0.82–1.00 | Layout III |
| Total design thrust of high-lift propellers (N) | Continuous | 420–630 | Layout III |
| Payload mass (kg) | Continuous | 41–82 | Variable payload |

ᵃ NACA 63-412, NACA 4412, NACA 23012, Clark Y, and NACA 65-215.

## 3.2 X-57 电动飞机多学科设计优化

本文以 NASA X-57 Maxwell Mod II 为基准构型，开展机翼与电推进系统的多学科设计优化。减小机翼面积有助于降低巡航时的摩擦阻力。然而，在飞机重量和空气密度给定的条件下，机翼面积越小，满足相同失速速度限制所需的最大升力系数越高。采用分布式电推进时，螺旋桨滑流可提高其覆盖翼段的局部气流速度，从而增大机翼的低速升力（NASA，2026）。

翼展及安装间隙要求限制了机翼前缘可布置的螺旋桨数量及直径。反过来，螺旋桨的直径及展向位置又决定了滑流对机翼的覆盖范围。因此，本文针对给定的飞行任务，在不同载荷需求下对机翼几何参数、推进布局及推进系统运行参数进行联合优化。

### 3.2.1 层级混合设计空间

如图 7 所示，推进布局决定了螺旋桨设计变量的激活状态。布局Ⅰ将两个翼尖螺旋桨的直径和转速作为设计变量。布局Ⅱ的主推进螺旋桨沿机翼前缘分布，相应的设计变量包括螺旋桨数量、直径缩放系数及展向布置宽度比。布局Ⅲ保留了布局Ⅰ的翼尖螺旋桨，并进一步引入辅助增升螺旋桨的几何及运行参数。仅当构型配备翼梢小翼时，其长度与半翼展之比及倾角才作为设计变量。设计变量及其总体取值范围与激活条件见表 X。

![图 7](Chapter-3/Propulsion-Layouts/Fig7.svg)

**图 7** X-57 电动飞机的推进布局。（a）布局Ⅰ，翼尖推进。（b）布局Ⅱ，前缘分布式推进，以 8 个主推进螺旋桨为例。（c）布局Ⅲ，翼尖主推进与辅助增升推进相结合，以 8 个辅助增升螺旋桨为例。

**表 X** X-57 电动飞机的设计变量及其激活条件

| 设计变量 | 类型 | 取值范围或选项 | 激活条件 |
| --- | --- | --- | --- |
| 推进布局 | 类别型 | Ⅰ、Ⅱ、Ⅲ | 所有构型 |
| 机翼翼型 | 类别型 | 5 种翼型ᵃ | 所有构型 |
| 翼梢小翼 | 类别型 | 无、有 | 所有构型 |
| 主推进螺旋桨桨叶数 | 有序离散型 | 2、3、4、5 | 所有构型 |
| 分布式主推进螺旋桨数量 | 有序离散型 | 2、4、6、8、10、12 | 布局Ⅱ |
| 增升螺旋桨数量 | 有序离散型 | 4、8、12 | 布局Ⅲ |
| 增升螺旋桨桨叶数 | 有序离散型 | 4、5 | 布局Ⅲ |
| 机翼展弦比 | 连续型 | 7.5–13.5 | 所有构型 |
| 机翼面积（m²） | 连续型 | 9–17 | 所有构型 |
| 四分之一弦线后掠角（°） | 连续型 | 0–4 | 所有构型 |
| 机翼梢根比 | 连续型 | 0.35–0.85 | 所有构型 |
| 翼根扭转角（°） | 连续型 | 2.0–4.5 | 所有构型 |
| 翼尖扭转角（°） | 连续型 | −2.2 至 1.5 | 所有构型 |
| 上反角（°） | 连续型 | 0.2–3.5 | 所有构型 |
| 机翼折点处归一化弦长缩减量 | 连续型 | 0.32–0.76 | 所有构型 |
| 翼尖螺旋桨直径（m） | 连续型 | 1.41–1.90 | 布局Ⅰ、Ⅲ |
| 翼尖螺旋桨转速（rpm） | 连续型 | 2350–2900 | 布局Ⅰ、Ⅲ |
| 主推进器展向布置宽度比 | 连续型 | 0.38–0.78 | 布局Ⅱ |
| 主推进螺旋桨直径缩放系数 | 连续型 | 0.82–1.15 | 布局Ⅱ |
| 翼梢小翼长度与半翼展之比 | 连续型 | 0.04–0.12 | 配备翼梢小翼 |
| 翼梢小翼倾角（°） | 连续型 | 45–80 | 配备翼梢小翼 |
| 增升螺旋桨直径（m） | 连续型 | 0.45–0.69 | 布局Ⅲ |
| 增升推进器展向布置宽度比 | 连续型 | 0.70–1.00 | 布局Ⅲ |
| 增升螺旋桨转速（rpm） | 连续型 | 4500–5900 | 布局Ⅲ |
| 离场阶段辅助电机电压比 | 连续型 | 0.82–1.00 | 布局Ⅲ |
| 初始爬升阶段辅助电机电压比 | 连续型 | 0.82–1.00 | 布局Ⅲ |
| 增升螺旋桨总设计推力（N） | 连续型 | 420–630 | 布局Ⅲ |
| 载荷质量（kg） | 连续型 | 41–82 | 载荷可调时 |

ᵃ 包括 NACA 63-412、NACA 4412、NACA 23012、Clark Y 和 NACA 65-215。
