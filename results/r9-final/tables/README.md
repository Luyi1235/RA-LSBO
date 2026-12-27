# 论文取数与复核

[返回总页](../README.md) · [原始来源](../sources/README.md)

## 三案统一取数

正文外部对比统一采用[六方法专表](../external6/README.md)，无需再筛选算法。下列汇总表还包括 A1、A2、A3 和解析 Sobol 参照。三案 GA 均为 mixed_variable_ga。解析 GA 的 530007、530015 未取得可行解，保留行并将 best 留空。[单独存档](../additional/)与论文表分开。

- [N64 论文主表](paper_n64.csv) 共 28 行。case 取 v0.4、A、B，metric 分别为最小化分钟数、最小化 Wh、最大化 R9 运输效用。以 mean 和 sd 为主要统计量。median、q25、q75 保留作补充。原始小数在制表时再舍入。
- [四个预算的统计表](paper_summary.csv) 共 112 行。[逐种子底表](paper_per_seed.csv) 共 2,240 行，唯一键为 case、method、budget、seed。外部比较取 common 和 external，消融取 common 和 ablation。passive 仅作参照。解析组的种子与 X-57 不匹配，两案之间也不合并目标。
- 每个种子取截至检查点的最优可行值。按成功种子求算术平均和样本标准差，方差分母为 solved − 1。无可行解的轨迹保留空值，同时列出 solved 和 seeds。在线可行率的分母为全部种子的在线评价位。标准差反映跨种子离散程度。
- ra_wins、ties、ra_losses 只计双方成功的种子。解析算例平局容差为 1e−8 秒，X-57 沿用精确平局。sign_p_raw 为去掉平局后的双侧精确符号检验原始值。中间检查点只作描述。解析 v0.4 的原始统计协议及结果仍在冻结目录。本次改变展示方式的时间晚于原始实验。
- [解析外部回执复核](analytical_v04_fallbacks.csv) 列出五种外部对照每条轨迹的外层兜底次数及最佳点来源。none 表示未触发外层兜底，shared 为共享起点，unsolved 为未找到可行解。随机搜索本身的随机采样不算外层兜底。

## 专项表

- [X-57 N64](x57_n64.csv) 含两案各 9 行。外部对比筛选 study 为 common 或 external，消融筛选 common 或 ablation。common 为同一批 RA-LSBO，每案只有一份。
- X-57 外部对比共 6 种方法。ArchSBO 的 algorithm 为 `archsbo_kpls_gate_random100`。需要逐次收敛曲线时，在 [A 轨迹](../sources/ArchSBO/caseA/all20-n64/trajectories.csv) 和 [B 轨迹](../sources/ArchSBO/caseB/all20-n64/trajectories.csv) 中按 arm、seed、evaluation 取 best。初次取得可行解前留空。Case B 的 [raw_checkpoints.csv](../sources/ArchSBO/caseB/all20-n64/raw_checkpoints.csv) 用于原始载荷能效分析。
- [X-57 检查点](x57_checkpoints.csv) 以 case、method、seed、budget 为唯一键。N8 为共用起点。N16、N32、N48 和 N64 为累计预算。best 是当时最佳可行目标，空白表示未取得可行解。feasible 为累计可行数，online_usable 从 N9 起计。
- [X-57 统计](x57_summary.csv) 包括 all20、original6 和 added14。all20 已包含另两个子组。均值、中位数、样本标准差和按线性插值求得的四分位数基于已获得可行解的种子。solved 和可行率使用全组分母。统计单元为种子，重复的评价点不作为独立样本。
- [消融配对](../ablation20/paired.csv) 和 [外部配对](../external20/paired.csv) 按相同种子和预算比较。ra_advantage 为 A 对照减 RA 的储能差，或 B 的 RA 减对照的效用差。双方都有可行解才计算差值。零差按平局记录。相对改善以对照为分母。mean_seed_gain_pct 先在各配对种子计算再取平均，gain_on_paired_means_pct 以配对组均值计算。两组中位数的相对差单独标注。
- N64 全组提供未校正的双侧精确符号检验，去掉平局。没有零差或相同绝对差时另列配对 Wilcoxon 精确检验。其余空白代表该检验未报告。子组和中间预算用于描述。
- [解析逐种子](analytical_v04_checkpoints.csv) 和 [解析汇总](analytical_v04_summary.csv) 只取 v04。RA 为完整方法，best 以分钟计，越小越好。这两张专项表涵盖解析消融和被动参照，已在原冻结统计量旁补列 mean 和 sd。med_s 与 avg_s 为配对秒差。Sobol 只作被动参照。

在 results/r9-final 目录下用 Python 3.11+ 与 SciPy 执行下列命令。普通复算核对输入清单，audit_analytical.py 核验原批次的七个外部算法压缩包并按论文范围分表，--full 需要全部归档分片。绘图另需 Matplotlib。

```bash
python rebuild.py
python audit_analytical.py
sha256sum -c tables.sha256
python rebuild.py --full
python plot_pairs.py
```

不要递归拼接 sources 的各预算快照。原始导出中存在重复参照与累计轨迹，论文统计统一从本目录和两组配对表读取。

[分表规则](../report_scope.py)统一指定六方法及独立存档目录。清单 tables.sha256 覆盖正文、消融和单独归档的生成表。
