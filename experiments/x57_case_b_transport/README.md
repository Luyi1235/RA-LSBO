# Case B · 固定能源条件下的任务载荷运输能效

固定几何参数与离散构型后改变设计载荷，检查最优载荷与最优运输能效的排序能否分离，同时观察能量、低速和其他约束。这里仅运行工况资格试验，不运行算法排名或挑选有利种子。

## 载荷口径

[NASA NTRS 20190033418，第 9 页表 3 后和第 10 页任务比较](https://ntrs.nasa.gov/api/citations/20190033418/downloads/20190033418.pdf#page=9) 将 X-57 Mod II 的 41 kg 科研仪器计为任务载荷。借用该量级构造一个可变任务设备载荷。飞行员和必需机载系统不参与运输收益。1156 kg 是已有概念模型的合并标定量，无法据此鉴定真机质量分解。41 kg 是研究设定，20.5–61.5 kg 是以其 50% 和 150% 为端点的敏感性区间，均不代表各布局获准装载的质量。

- 固定项 1115 kg 加上设计载荷 m 和翼重 W。保留原标定系数，按 1115 + m + W 迭代求解翼重。设计质量与任务质量相同。41 kg 恢复原模型。保留既有结构代理和 31.4 m/s 低速限值。每个载荷对应一次重新定尺寸的概念设计，不在同一架飞机上超重运行。
- 沿用基准重心点增减质量的简化，保持电池、电气辅助功率和任务剖面，未模拟载荷位置、体积及额外用电。未将 NASA 报道的某一构型总重作为跨构型适航限值。模型未验证真实装载与配平包线。
- 航段含储备，主巡航段为 47.5 nmi。[既有任务说明](../x57_case_c_qualification/)估算含储备段累计无风航迹约 106.2 nmi。固定距离 D 时，最大化 mD/E 等价于最大化 m/E。主指标 kg_per_kWh 用全任务储能消耗。另列 cruise_credit_kg_km_per_kWh，按主巡航 87.97 km 折算，不把储备段记作运输收益。端输出 47,000 Wh 是独立约束。
- 完成但违约的任务保留原始能效，只有全部约束满足且通过 Direct 失速异常检查时才有 feasible_score。提前终止保留已证实的端输出下界，储能和能效留空。数值失败单列。

## 设计与判断

| 名单 | 载荷 kg | 组合 | 复用 | 新调用 |
|---|---|---:|---:|---:|
| [Formal320 分层选取的 24 个几何](../x57_case_c_qualification/roster.json) | 20.5、40、41、61.5 | 96 | 22 | 74 |
| [6 个开发种子各前两个初始化点](https://github.com/Luyi1235/RA-LSBO/tree/ce3b3cfc380b7c925dc8108a36e79c59783f4b2e/results/x57-cold-nested-four-fresh-20261211-210347) | 20.5、41、61.5 | 36 | 12 | 24 |

只复用原始 41 kg 等价任务。先用两种布局各一个 41 kg 点复测能耗、末态 SOC、结构和失速，再运行其余 96 次。reference.json 保留原提交、任务键、响应哈希与 Direct 筛查后的反馈。build_reference.py 供维护者在已有两份归档的仓库根目录用 python -m experiments.x57_case_b_transport.build_reference 重建，不由工作机自动运行。

1. 分组看按载荷统计的可行数、早停、数值异常、能量与失速等违约。未观测的后续约束不计为满足。
2. 同几何比较每对载荷的完整评价与共同可行子集，记录能效增大次数和可用状态变化。重定尺寸使翼重可能随载荷略变。
3. 跨几何统计轻载优于重载的可行配对。特别看历史组 40 对 41 kg，在储能节省超过 1/41 时轻载胜出。另看最高能效样本是否集中在上界。比较的点对共享几何，不能当成独立统计样本。
4. 若优选几何只能靠增载提升能效，或高载荷均被单一约束排除，应报告这一局限。区间内少数检查点不能证明连续单调性。工况判断独立于任何算法胜负。

## 在工作机运行

使用原 Windows Rcaide_vsp 解释器和 D:/RA-LSBO/x57-qualification-v1-final/physical-base。直接运行本目录 run.py。可在仓库根目录执行

~~~powershell
& 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe' -B -u .\experiments\x57_case_b_transport\run.py --workers 12
~~~

可选 --prepare-only 仅验证和保存计划。默认 12 个单线程并行任务，显示进度和预计剩余时间。重复运行同一命令核验已结算结果并续跑，未结算的已启动任务会保留并提示检查。结果自动上传至 results/x57-case-b-transport-代码SHA前十位。pairs.csv 每行一个几何与载荷组合，report.json 包含分组与配对分析，evidence.jsonl.gz 只含本次新增任务。与 Case C 共用工作机派发程序，保留原入口默认行为。

本地无仿真测试命令为 python -B -m unittest experiments.x57_case_b_transport.test_transport experiments.x57_case_c_payload.test_payload 。
