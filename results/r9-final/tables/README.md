# 论文取数与复核

[返回总页](../README.md) · [原始来源](../sources/README.md)

- [X-57 N64](x57_n64.csv) 含两案各 9 行。外部对比筛选 study 为 common 或 external，消融筛选 common 或 ablation。common 为同一批 RA-LSBO，每案只有一份。
- [X-57 检查点](x57_checkpoints.csv) 以 case、method、seed、budget 为唯一键。N8 为共用起点。N16、N32、N48 和 N64 为累计预算。best 是当时最佳可行目标，空白表示未取得可行解。feasible 为累计可行数，online_usable 从 N9 起计。
- [X-57 统计](x57_summary.csv) 包括 all20、original6 和 added14。all20 已包含另两个子组。均值、中位数、样本标准差和按线性插值求得的四分位数基于已获得可行解的种子。solved 和可行率使用全组分母。统计单元为种子，重复的评价点不作为独立样本。
- [消融配对](../ablation20/paired.csv) 和 [外部配对](../external20/paired.csv) 按相同种子和预算比较。ra_advantage 为 A 对照减 RA 的储能差，或 B 的 RA 减对照的效用差。双方都有可行解才计算差值。零差按平局记录。相对改善以对照为分母。mean_seed_gain_pct 先在各配对种子计算再取平均，gain_on_paired_means_pct 以配对组均值计算。两组中位数的相对差单独标注。
- N64 全组提供未校正的双侧精确符号检验，去掉平局。没有零差或相同绝对差时另列配对 Wilcoxon 精确检验。其余空白代表该检验未报告。子组和中间预算用于描述。
- [解析逐种子](analytical_v04_checkpoints.csv) 和 [解析汇总](analytical_v04_summary.csv) 只取 v04。RA 为完整方法，best 以分钟计，越小越好。解析汇总沿用冻结定义，med_s 与 avg_s 为配对秒差。Sobol 只作被动参照。

在 results/r9-final 目录下用 Python 3.11+ 与 SciPy 执行下列命令。普通复算核对输入清单，完整复核需要下载所有压缩分片。绘图另需 Matplotlib。

```bash
python rebuild.py
sha256sum -c tables.sha256
python rebuild.py --full
python plot_pairs.py
```

不要递归拼接 sources 的各预算快照。原始导出中存在重复参照与累计轨迹，论文统计统一从本目录和两组配对表读取。
