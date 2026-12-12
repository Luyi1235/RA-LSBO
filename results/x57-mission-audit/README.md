# X-57 任务距离与电量复核

复核对象为固定的 [Formal320](https://github.com/Luyi1235/RA-LSBO/tree/fca0e5748b498bf40863374bd5318846ae784a13/results/x57-formal320-fresh-20261130-140519)。本次只读取账本，不改变正在运行的实验，不调用 RCAIDE。

## 论文与汇报用语

基准工况采用包含 11 个航段的 X-57 概念设计任务。在无风假设下，根据各航段的速度、高度变化及仿真时长估算，**全任务累计水平航迹长度约为 106.2 nmi（196.7 km），含储备航段**。其中，主巡航段设定为 47.5 nmi。优化目标是在满足工程约束的条件下最小化全任务电池储能消耗。

推荐图表简称为“基准任务（累计水平航迹约 106.2 nmi，含储备段）”。任务参数表单列主巡航距离。已提前终止的评价没有飞完整条航迹。

The baseline mission comprises 11 segments. Under a no-wind assumption, the estimated cumulative horizontal path length is 106.2 nmi, including the reserve segments. The main cruise segment covers 47.5 nmi. The objective is to minimize battery stored-energy depletion over the mission subject to the engineering constraints.

## 主巡航段参数与距离复核

47.5 nmi 是主巡航段指令距离，等于 87,970 m。配置名仍带 55 nmi，基础模板为 50 nmi，实际加载的 v4 任务覆盖了模板值。所有 5,965 条完整记录的主巡航距离和 11 段时长一致，另有 2,865 次工程超限早停和 2 次未收敛。启动、滑跑和最终接地未纳入。第一段从高度 0、空速 45 m/s 开始，末段停止在 500 ft。

|航段|时间 min|无风水平航迹估计 nmi|六个 RA 最佳设计平均端输出 kWh|
|---|---:|---:|---:|
|离场及爬升到 8,012 ft|12.71|19.18|18.045|
|主巡航|27.13|47.50|17.653|
|主下降与下风段|16.23|27.02|1.569|
|储备爬升、巡航和下降|5.15|9.60|4.345|
|Baseleg|2.00|2.89|0.271|
|合计|63.21|106.19|41.883|

距离由分段时长、速度和高度变化重建，假设无风、恒定垂速、匀速或线性变速，按水平速度积分。未直接读取机体位置向量。累计航迹长度、机场间位移、最大航程是三个不同量。下风段结束累计 93.69 nmi，随后还模拟了储备段及 Baseleg。不能用 106.19 nmi 宣称飞机最大航程，也不能直接从中减去储备航段就当成机场间航程。

六个种子最优设计取原始 RA 加共享初始化的 320 次历史，平均储能消耗 44.086 kWh，平均内损 2.203 kWh，平均末端电荷 SOC 25.16%。47 kWh 约束为电池端输出，47.5 kWh 为比较用性能目标，二者和 47.5 nmi 的定义均不同。详见 [segments.csv](segments.csv) 和 [summary.json](summary.json)。

## 模型适用范围

- 模型基于 X-57 的概念设计变体。前缘分布式方案采用统一油门组的巡航推进器，不等价于 NASA Mod IV 的巡航与增升两套推进系统。低速约束使用经验增升近似。
- 任务六处邻接段速度不连续。例如第二爬升结束为 43.106 m/s，主巡航为 54.052 m/s。现有账本的电能平衡不证明跨段动能处理正确。需检查状态向量并对连续过渡任务做同设计配对验证。
- Reserve_Cruise 是 6 英制英里，约 5.214 nmi。任务实际计入储备段并另要求最终 SOC 不低于 15%。需要说明两者各自的任务目的，不作适航合规推断。
- 原机模板和工作机的源文件通过 restore_assets 处理换行差异。脚本使用归档运行数据核实速度区间及任务参数，未在 Windows 上重新执行模型。

## 复现

本脚本只依赖 Git 和 Python 标准库。在含下述结果提交的克隆根目录执行，输出路径应为新目录。

```console
git fetch --no-tags origin results/x57-formal320-fresh-20261130-140519
python -B experiments/x57_mission_audit/audit.py --output mission-review-local
```

## 储能消耗与端输出能量的关系

在 Formal320 全部 5,965 次完整评价中，两者的 Pearson 相关系数为 0.999811，Spearman 相关系数为 0.999391。目标储能消耗不超过 47,500 Wh 的 4,189 次完整评价中，没有一次违反 47,000 Wh 的端输出上限，仍有 2,132 次违反其他约束。这一结果支持在新工况设计时检查目标与风险的重叠程度。

[分布局、推进器数量及低能耗子集的统计](energy_relation.csv)按完整调用计数，包含重复设计和所有算法。最优值附近定义为目标与同种子所有算法已观测的最佳可行值相差不超过 1%，包括非可行的完整评价。该分组只用于事后描述。提前终止与未收敛的记录缺少完整目标，未纳入相关系数。结果不能用于推断早停反馈对主动选点的因果作用。

在仓库根目录运行 `python -B experiments/x57_mission_audit/energy_relation.py` 可输出 CSV，另需 SciPy。
