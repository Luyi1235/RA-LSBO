# Case B · 风险跨构型共享的双因素对照

目标为检验阶段能量与完成风险的跨构型共享、工程裕度的跨构型共享能否分别节省评价。沿用开发集和原始 Direct，不覆盖任何历史结果。本次只评价表中最后两行。无须下载或重跑旧消融。

|实验臂|完成、巡航及剩余能量共享|其余五项工程裕度共享|轨迹|
|---|---|---|---|
|Direct|开|开|[固定参考](https://github.com/Luyi1235/RA-LSBO/tree/610029bc943da0158a14cff35492686d49ab99aa/results/x57-case-b-six-8da0f195ba-n64)|
|no_cross_branch（原 A2）|关|开|[固定检查点](https://github.com/Luyi1235/RA-LSBO/blob/be2d8c82d86e36e123577b117f45f7dd51a4a0e8/results/x57-case-b-ablation-8814166728-n64/checkpoints.csv) 仅取该臂的 24 行，保存在 a2.csv|
|local_margins|开|关|新增 336 次|
|local_risk|关|关|新增 336 次|

## 解释范围

构型按五个规范化离散变量的组合划分。工程裕度包括失速、SOC、电池电流、带载电压与结构。关闭共享时，按构型分别收集各约束有效标签，独立缩放和拟合。没有观测时该项概率取中性先验 0.5。冷启动时及分支仅有 1–2 条有效标签时使用零边界 BoundaryGP，性能阶段有至少 3 条时使用原有 fit_gp。所有阶段均保留真实约束验收和原有异常隔离。已知解析筛选不受开关影响。松弛候选按与完成模型相同的掩码与潜变量最近邻选择分支。

两组新臂均保留部分观测、VAE、性能 GP、EI、候选生成、局部搜索和第 33 次均值切换。local_risk 隔离的是固定表示下风险代理对其他构型观测的直接利用，性能表示、可行最优值、搜索历史仍在构型间共享。原 A2 是检验新增风险通道的主消融。local_risk 同时限制了原有的工程信息共享，局部样本数量也会影响拟合选择，不能将 Direct 与 local_risk 的全部差异计为层级核的贡献。两组共有的工程裕度退化可以用 local_margins 与 local_risk 的配对比较控制。

## 工作机执行

在固定提交的干净工作树中运行 PyCharm 配置 X57_CaseB_Risk_Sharing64 或使用下列命令。脚本启动时先检查已有物理源文件、输入、12 条首轮提案。若只检查而不执行物理评价，可附加 --prepare-only。

~~~powershell
& 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe' -B -u .\experiments\x57_case_b_sharing\run.py --workers 12
~~~

沿用六个开发种子，8 条共享初始化后每组每种子在线 56 次，最多 12 条单线程轨迹并行。同一轨迹逐点更新。每个检查点分别累计新增 96、288、480、672 次真实评价。进度与日志位于 D:/RA-LSBO/runs/x57-case-b-sharing-代码SHA前十位，结果自动发布至 results/x57-case-b-sharing-代码SHA前十位-n16、-n32、-n48、-n64。断点用原命令续跑，已启动但未结算的工件需要先核查。验收标志 VERIFIED_CASE_B_SHARING 672。

## 预先约定的分析

- 主指标为第 64 次最佳可行载荷与任务储能消耗之比，单位 kg/kWh。同步报告已有可行解的种子数，单方无解不作能效百分比计算。全部 6 个种子保留。
- 次指标为达到 1.25 kg/kWh 的受限时间。未达标按节点加一计。首解仅比较零可行初始化的两个种子。保留 16、32、48、64 次检查点，检查点不能视作独立重复。
- paired.csv 和 comparison.csv 中，正值代表开启相应共享更有利。按同种子计算能效差和提前量。可由每个种子的 energy_completion_given_margins 减去 energy_completion_without_margins 得到交互效应，能效使用绝对差，四臂共同可行时才计算。该开发性分析不替代独立验证。
- 各新臂的逐点评价记录保留 risk_audit.local_margin_counts。检查点会用实测历史重新核对当前分支的可用标签数。不同构型之间的性能共享一直保留。
