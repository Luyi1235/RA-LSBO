# X-57 Case B 与 Case C 技术可行性

## 结论与证据范围

建议优先做 **Case C 的双航程版本**。它保留正常任务的昂贵性能目标，又能单独检验部分响应是否帮助发现同时满足两个任务的飞机设计。Case B 的距离版本也可以复用冻结物理模型，适合作为已知目标下的约束边界搜索。两个问题都需要新的实验合同。本文的结论来自代码、归档和纯配置函数检查，尚未实测新距离的物理收敛、可行比例或设计排名。新增 RCAIDE 调用为 0。

审计基准为 [算法和调度 866f99a6](https://github.com/Luyi1235/RA-LSBO/tree/866f99a6f09dedb548a9462a4c4cacbbf26e28aa) 与 [任务审计 197f7193](https://github.com/Luyi1235/RA-LSBO/tree/197f719375e2f83c906eb3fb863b1a2dbd14645a/results/x57-mission-audit)。工作机物理源为 `D:/RA-LSBO/x57-qualification-v1-final/physical-base`，当前修正版 `distance_47.5.json` 为配置参照。审计报告中的 `segments.csv`、`energy_relation.csv` 与 README 分别用于核对距离、能耗口径和模型限制。

当前 47.5 nmi 是主巡航设定，11 段概念任务的无风累计水平航迹约 106.19 nmi，含储备段。配置名残留 `55nmi`，飞机模板的 `mission_setup()` 写 50 nmi，实际运行由 v4 配置覆盖至 47.5 nmi。约束是电池**端输出**不超过 47,000 Wh，性能是全任务电池**储能消耗**，47,500 Wh 是 Case A 的报告阈值。5,965 条完整记录中两项能耗的 Pearson 相关为 0.999811，靠近各种子最佳可行点时降至 0.987648。两种能耗必须分别保留。任务有六处邻段速度不连续，末段止于 500 ft，论文宜沿用概念任务口径。[固定任务审计](https://github.com/Luyi1235/RA-LSBO/blob/197f719375e2f83c906eb3fb863b1a2dbd14645a/results/x57-mission-audit/README.md)

## Case B — 固定能源下的最大主巡航距离

令 $x$ 为原层级混合飞机设计，$d$ 为主巡航距离，$s_d$ 为只改变 v4 主巡航距离的任务。求 `max d`，约束为 $x\in\mathcal X$、$d\in[d_\min,d_\max]$、任务完整求解、$E_{term}(x,s_d)\le 47000$ Wh，且全部冻结工程约束 $g_j(x,s_d)\le0$。保持电池配置、初始 SOC、末态 SOC 和储备航段。由于任务结构固定，增加 $d$ 也增加本概念任务的无风累计航迹。论文报告主巡航距离，并可另列累计航迹。距离上下界须在今后的校准后冻结，并报告解是否触及上界。

外层新增一个总是激活的连续坐标 `cruise_distance_nmi`，内层物理 `Candidate` 保持原 schema。用 `(x,d)` 定义提案和重复身份，`x` 单独用于飞机构型分析与几何预筛。推荐在优化器连续特征端拼接固定归一化的 $d$，保留 VAE 对构型的表示与分支定义。也可在优化器侧给 `DesignSpace` 加坐标，但须复核依赖连续维数的特征分组、激活掩码、局部优化及模型训练路径。初始名单按布局及距离覆盖冻结，跨距离新增观测，原 47.5 nmi 观测只能作为该距离的数据。

每次派发从基准配置复制一份任务描述，只改变 `mission.cruise_distance_nmi`，以原飞机候选和任务描述构造请求。物理 `worker.evaluate()` 已调用 `runtime.setup()` 与 `configure_mission()`，后者写入 `cruise.distance = d * 1852`。当前段顺序未变，停机钩子仍能按段校验。物理配置内容需有独立哈希，并与父合约、飞机哈希、任务 ID、源文件指纹和 worker 版本一起写入请求及账本。

风险代理需要接收距离。完成风险与任务相关工程约束使用飞机特征和 $d$，层级共享仍按飞机分支。归档状态出现数值不收敛时，按原反馈合同保留缺失完成标签，能量违约仅由已核验下界或完整观测提供。`E_cruise` 指截至主巡航结束的累计端输出，段名相同但暴露时间随 $d$ 变化，不能将不同距离的原始 Wh 视作重复观测。建议第一版对两个分量都显式条件化 $d$，在保留相同前缀和同一归一化单位的基础上估计异方差或暴露时间效应。后续可测试将巡航前量与巡航单位距离增量分开，但早停只有已验证的实际阶段和累计下界。主巡航未完成时 `E_cruise` 保留缺失，已核验的终端下界可供预先定义的能量回退使用。同一条下界只能影响一次能量可行性因子。剩余段几何相同，入段电池状态会随 $d$ 变化，剩余能量也需距离输入。拟合及 Torch 局部优化必须共用同一核和尺度，保留独立后验对齐测试。

$d$ 在提出候选时已知，纯最大航程版可移除性能 GP 与均值切换。已有可行解时利用 `max(d − best_d, 0) × P(可行 | x,d)` 或预先指定含探索项的约束边界采集。零可行时优先学习可行性并覆盖距离及布局。可行概率有赖完成风险、能量与其他约束，乘积分解须明确条件与近似。报道同调用预算下的最大已验证距离、首解和达标调用数，并记录达到上界的比例。需要保留昂贵性能目标时，可另设以 $x$ 为变量、用昂贵的距离查询求出 $R(x)$ 的嵌套问题，所有内层查询均计费，只有验证局部单调性后才可用括区。另一个定义是在预先规定的服务距离下最小化储能消耗，并将长航程设为约束，实质就是 Case C 的距离版本。固定距离数据无法证明跨距离单调性或可泛化性。

## Case C — 正常和高需求双任务设计

令 $s_N$ 为正常任务，$s_H$ 为高需求任务，求 `min E_stored(x,s_N)`，约束为 $x\in\mathcal X$，并且两个任务都完整求解，分别满足 $E_{term}(x,s_t)\le47000$ Wh 与全部冻结工程约束 $g_j(x,s_t)\le0$，$t\in\{N,H\}$。没有新增飞机设计变量。两个任务的距离和其他场景量是预先固定的任务上下文。仍可另报正常任务 47,500 Wh 性能目标，但只有两个任务都通过才计作可行达标。

首选同一飞机、同电池、同初始 SOC、同高度速度剖面和储备段的两个独立距离任务。正常任务用 47.5 nmi，高需求的距离待以后由预先声明的小样本同设计配对确定。以归档六个最佳设计的主巡航均值 17.653 kWh / 47.5 nmi 作局部尺度，增加 5 或 10 nmi 分别约增加 1.86 或 3.72 kWh 巡航端输出。归档这些设计全任务平均端输出约 41.883 kWh，对 47 kWh 平均余量约 5.12 kWh。这些只是配置筛查量级，电池状态、后续段与求解会变化。优先验证高需求会排除一部分正常任务优胜设计，同时仍有交集可行解。若两个距离任务的设计排序基本相同或高需求可行域包含关系使一侧约束近乎冗余，应把结论限定为服务距离与能量余量，论文中单列约束活跃率、支配关系、排序变化和全种子结果。[归档分段审计](https://github.com/Luyi1235/RA-LSBO/blob/197f719375e2f83c906eb3fb863b1a2dbd14645a/results/x57-mission-audit/segments.csv)

每个 $(x,t)$ 单独启动 worker，从新 `nexus`、初始 SOC 和私有工件目录运行。物理准备前可共享一次确定性的飞机几何预筛。正常完整反馈的储能消耗训练原性能 GP，正常与高需求各自的完成、能量、SOC、失速和其他约束进入其任务风险头。高需求储能消耗可以归档，也可以为特定后续模型提供辅助任务，第一版保持性能目标由正常任务决定。层级 VAE 共享飞机表示，风险头先分任务独立拟合，再以任务核或共享巡航前响应检验跨任务信息转移。联合可行概率可先明确采用按任务分解的近似，并用双任务真值检验校准。高需求未运行时标签缺失。任何一个任务已证实失败时，该飞机不能成为联合可行最优值；正常任务如有完整值，其性能标签仍然有效。一次设计或任务候选优化完成后，用相同任务历史、任务标识和冻结排序次序更新所有相关代理。

可以在未来比较正常先、高需求先及固定双评估。仅在第一任务提供可核验的不可行证据且冻结策略允许时，跳过第二任务以节省调用。数值非收敛和基础设施失败应保留独立状态。两任务巡航前的段定义相同，现有 worker 只有最终响应和段诊断，直接复用求解状态需要另行验证 SOC、热态、数值积分、飞机状态和整任务一致性。可先共享观测模型，不做物理续算。若允许设计与任务联合选点，应记录下一任务的期望信息收益、调用成本和未观测机制，并用固定双任务评估作对照。

## 载荷和气象支持

v4 `normalize_settings()` 使用严格字段白名单。载荷、逆风和温度偏差均缺少任务入口。`X57_Analysis.vehicle_setup()` 的 `max_payload` 是属性上限，汇流排上的 `bus.payload` 是 10 W 辅助电气负载。`model/Procedure.py` 更新设计相关翼重、`max_takeoff`、CG；`propulsion_research.install()` 的 `weight()` 将 `takeoff` 同步为设计后的 `max_takeoff`，并传播到配置及分析对象。单独改模板起飞重会被覆盖。以后若开发增载任务，应版本化任务级运营载荷和装载位置，明确空机、固定电池和任务载荷的质量账本，并联动当前飞行质量、MTOW 限值、CG、惯量、配平、功率、失速与结构口径。`candidate_evaluator._structural_ratio()` 和 `postprocess` 失速公式目前依赖 `max_takeoff`，需要区分实际飞行重量与结构设计载荷。`simplified_powered_lift.calculate()` 也受任务最低 SOC 与峰值功率影响。载荷实现必须在单独的候选物理快照完成设计质量和任务质量的对照验收。

`X57_Analysis.base_analysis()` 使用标准大气。冻结配置没有气象输入，当前任务审计采用无风。逆风路线需要把 TAS 与地速、地面航迹距离、时间和能耗联动，并定义逆风作用航段。高温则涉及密度、推进、热状态、电池/电机运行包线和机场气象定义。缩放无风巡航距离可作离线敏感性近似，不能作为带风的已验证高需求任务。首轮建议选只改变距离的 Case C。若工程上需要独立的竞争机制，再将增载或气象作为下一轮物理扩展。

## 文件和合同改造清单

| 层 | 本次核对的入口与后续改动 |
|---|---|
| 物理任务 | 冻结 `problems/x57/mission_profile.py::normalize_settings/configure_mission` 已允许任意有限正距离。`worker.py::evaluate` 读取请求配置。`problem.py::variable_schema/X57Problem`、`model/design_space.py` 保持飞机变量；`model/candidate_evaluator.py::evaluate_candidate` 逐次克隆 nexus。`model/X57_Analysis.py::mission_setup` 里的 50 nmi 是被覆盖的模板值。载荷与气象需要独立版本的物理改造。 |
| 当前 47.5 合同 | `experiments/x57_five_method_paper/run.py::prepare` 锁定资格归档路径 `preregistered_47_5.json`、`physical/configs/distance_47.5.json`、输出 `distance_47.5.json`、配置哈希、距离、物理源与 overlay 哈希、端输出上限和目标。计划另写定值。`x57_response_risk_pilot/run.py::main/archive_rows` 固定合约、归档和计划；`validate.py::validate` 绑定 Formal320 配置哈希。`x57_cold_nested_four/run.py` 的历史计划及测试也固定距离，三组 `publish.py` 归档旧文件名；资格 `launcher/run.py::prepare_inputs` 绑定文件名及散列。新增任务合同和任务清单，保持这些 A 入口兼容。 |
| 执行与身份 | `ra_lsbo/x57_live.py::X57LiveProblem` 对单个配置及 schema 做哈希、`canonical/verify_frozen` 拒绝错 schema 与文件变化。`x57_cold_worker.py::Dispatcher.evaluate` 与 `x57_five_method_paper/durable.py::execute` 的请求、目录和启动标记需绑定各任务。B 可由外层生成任务配置，C 可预冻结两个配置；不应通过覆盖单一共享配置完成动态距离。`run_x57_energy_stop_worker.py::install/main` 与 `x57_energy_stop.py::prefix_energy/verified_stop` 锁定阶段顺序、耗散前缀和 47 kWh 策略。保留数值物理验证，将任务合同与证据绑定。 |
| 原生搜索 | `x57_formal_native.py::FormalNative._accept/ask/tell` 当前从单一 `problem.config` 读距离并消费单行反馈。`x57_response_risk_pilot/adapter.py::ResponseNative._fit_energy/response_ask` 可作独立入口。复用 VAE、激活掩码、潜空间候选生成、`x57_native_slot.py::configure_native_search/acquisition_parts`、`x57_cold_sampling.py::freeze_roster` 的布局分层。B 扩充连续搜索点与已知收益；C 扩充任务聚合状态并保留正常性能 GP、EI 与原均值切换规则。 |
| 风险与反馈 | `x57_response_energy.py::evidence` 的 47.5 比较改为新入口的每条记录任务验证。`ResponseEnergyPosterior` 扩充上下文，保证训练和预测一致。`x57_energy_surrogate.py::energy_training_row` 当前按单距离校验，需按任务证据身份；`x57_cold_risk.py::CompletionPosterior/propose` 扩充特征和采集，`x57_cold_feedback.py::normalize` 保留结算语义并标记任务。`x57_cold_mock.py` 的 47.5 分支仅属现有模拟夹具。 |
| 物理联动 | `mission_solver.py::_wrap/install_mission_solver` 提供已收敛段证据。`energy_audit.py::audit_mission` 核对 SOC、端输出、内损和储能。`propulsion_research.py::install` 与 `simplified_powered_lift.py::calculate` 支持现有构型物理，距离版本应复用。对将来的载荷/天气版本，另验质量、功率、失速和操作包线。 |

## 计费和验证路线

B 每个合法 $(x,d)$ 物理 worker 启动计一次，C 每个 $(x,t)$ 启动计一次。双任务完整配对为两次，跳过为零次，物理早停、数值失败与启动后中断仍占一次。预筛和模型评估不计。另报工时、已评估的设计数、双任务完整数和未结算数。恢复使用相同请求哈希读取原始工件，已启动任务先核工件再结算，禁止静默重发。跨算法比较采用相同真实调用预算、共享名单与初始调用归属；如初始化或缓存复用，显式列出来源及物理/逻辑两本账。资格或嵌套距离查询单列全部开销。若两任务合用一条轨迹，优化器的设计更新步和累计真实调用是两个不同时间轴，性能 GP 的第 33 次均值切换应提前固定为可与正常任务序列对齐的逻辑位置，并记录实际对应的调用计数。

本次以 Python 标准库直接执行冻结 `normalize_settings()`，45、47.5、50、55 nmi 均通过配置验证，对应 83,340、87,970、92,600、101,860 m；额外的 `payload_kg`、`headwind_mps` 和 `temperature_deviation_K` 均被拒绝。该检查未构造飞机、未调用求解器。下一阶段先用模拟响应验证动态任务配置、错误任务拒收、恢复计费、双任务缺失处理、零可行启动和后验一致性。随后另行进行少量同设计物理配对，确认距离单调性、跨距离响应、联合可行交集与任务相关约束，再冻结正式先导的距离、种子、比较指标及预算。

| 交付范围 | 估计工程量 | 最大不确定性 |
|---|---|---|
| B 距离版 | 3–5 人日 | 距离条件化下的跨阶段响应与采集稳定性 |
| C 双距离版 | 4–7 人日，可复用 B 的任务合同 | 双任务计费、工件恢复、有效的性能与风险竞争 |
| C 增载 | 双距离基础上另约 4–8 人日 | 质量与配平模型、MTOW 与实际飞行质量的分离 |
| C 气象 | 另约 1–2 周，待确认冻结 RCAIDE 能力后更新 | 地速、航迹与热/大气影响的端到端验证 |

估算涵盖研发及零调用验证，不含未来真实仿真的排队和运行时间。优先完成共用任务合同与 Case C 双距离验证，再用相同合同实现 B 的已知航程目标。
