# 工作机绘图与复核

[返回绘图方案](README.md) · [查看原图与文献](literature.md) · [查看统计表](preview/tables.md)

## 快速运行

只画图可下载 [R9-plot-kit.zip](R9-plot-kit.zip)，在 GitHub 文件页选择 Download raw file。压缩包只含两个 Python 脚本、依赖版本、说明、18 个输入 CSV 和对应的 4 份原始校验清单。它对应[结果提交 7dd9223554](https://github.com/Luyi1235/RA-LSBO/tree/7dd9223554900be946aed916e1ecdcf084da427b/results/r9-final)。解压后进入 `r9-final` 目录。也可以在仓库的 `results/r9-final` 分支下进入同名目录。无需修改工作机的实验分支。

测试环境为 Python 3.12.16、NumPy 2.3.5、pandas 2.2.3、Matplotlib 3.10.8。绘图脚本不使用 RCAIDE、模型权重或联网接口。新建环境时按需安装依赖。下列命令从含有 `paper` 子目录的 `r9-final` 目录执行，适用于 Windows PowerShell。

```powershell
py -3.12 -m venv .venv-r9plot
$py = '.\.venv-r9plot\Scripts\python.exe'
& $py -m pip install -r .\paper\requirements.txt
& $py .\paper\plots.py --formats png pdf svg --dpi 300
```

已有依赖时，直接运行 `python paper/plots.py --formats pdf png svg --dpi 300`。默认输出到 `paper/build`，也可用 `--out` 指定新的目录。重复运行将更新该目录下同名文件。请保留原始归档和 `preview` 目录，工作机上的图形迭代写到 `build` 或新目录。用 `--formats pdf png --dpi 180` 对齐本页 PNG 的预览分辨率。PDF 为矢量，SVG 保留可编辑文字。图注和轴标签使用英文。

## 数据来源

| 输入目录 | 基本文件 | 额外文件与用途 |
|---|---|---|
| [Case A 联合归档](../case-a-ablation/caseA-n64/) | trajectories、checkpoints、paired | boundary 用于 F4。外部和消融共享同一条完整算法轨迹 |
| [Case B 工作机原轮次](../case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64/) | 同上 | boundary、reward_sensitivity、raw_checkpoints。提供 S2 的共享初始点与正式消融 |
| [Case B 外部对比](../case-b-external/caseB-n64/) | 同上 | reward_sensitivity、raw_checkpoints。四个外部方法，参考轨迹与原轮次一致 |
| [Case B 新 A1](../case-b-ablation-new-a1/archive/results/N64/) | 同上 | 只作补充，不纳入正式方法列表 |

文件名省略 .csv。每个文件按所在目录的 `SHA256SUMS.txt` 逐一校验。精简包中只保留绘图所需数据，清单仍是原始完整清单，未打包的物理工件不会被脚本读取。CSV 字节不能被编辑器或 Git 自动更换换行符。若校验失败，先核对 checkout 及换行设置，不要跳过校验。

## 如何修改

- [data.py](data.py) 管理固定六个种子、方法标识、轨迹重算、配对统计、设计变量和奖励重评分。P1–P3、F1 与 S1 从逐次台账导出的 `trajectories.csv` 重算，不从现有图片提数。独立目录可复核所有 1–64 的可行最优值和四个检查点。
- [plots.py](plots.py) 顶部的 `STYLE`、`SEED_COLORS`、`W` 与 `rcParams` 控制颜色、标记、双栏宽度及字体。`lead_panels` 生成 P1、P3，`matched_budgets` 计算各种子的参照值和达标时间，`efficiency` 生成 P2。函数 `convergence`、`paired`、`outcomes`、`aircraft` 分别生成 F1–F4。函数 `small_multiples`、`reward`、`supplement` 生成 S1–S3。调版式时无需修改统计代码。
- 脚本将两张主表写入 `tables.tex`。在 LaTeX 导言区加入 `\usepackage{booktabs}`，正文用 `\input{paper/build/tables.tex}`。文件自带两个 `table*` 环境，表号由主文档确定。这里的 [预览 PDF](preview/tables.pdf) 由独立 LaTeX 文档编译，Python 脚本只生成表格源码。T1 实验协议表在[方案正文](README.md)里。
- 横轴为单条轨迹的累计评价序号，包含八次初始化。颜色和折线仅用来区分方法。不要对台阶曲线作插值，不要从四个累计检查点相加重建评价量。

## 可直接使用的结果文件

| 导出 | 粒度与说明 |
|---|---|
| [targets.csv](preview/targets.csv) | 每个算例、种子和外部方法的原值及配对改善。`best_external` 取该种子最好的外部 N64 终值，`source_arm` 列出来源。`first_match` 为 RA-LSBO 首次达到该终值的位置，含初始化。各行共享同一 RA-LSBO 轨迹 |
| [B_raw32_vs_64.csv](preview/B_raw32_vs_64.csv) | Case B 每个种子在无奖励重评分下的最佳原始能效，单位 kg/kWh。四个对照取 N64，完整算法取 N32。最后一列为完整算法减最强对照 |
| [N64.csv](preview/N64.csv) | 每个算例、方法一行。含均值、样本标准差、中位数、计数、配对改善和探索性检验 |
| [seed_results.csv](preview/seed_results.csv) | 每条轨迹的首次可行序号、最终值和自主评价状态计数 |
| [checkpoints.csv](preview/checkpoints.csv) | 每节点的可行运行数。缺少任一可行运行时不计算完整样本的均值、标准差和中位数 |
| [paired_by_seed.csv](preview/paired_by_seed.csv) | 每个检查点和种子的两侧原值、配对差与百分比。缺一侧时该差值留空 |
| [contrasts.csv](preview/contrasts.csv) | 各节点实际配对数、胜平负、平均差及相对改善。符号检验和 Holm 校正仅用于 N64 正式对照 |
| [geometry.csv](preview/geometry.csv) | 12 个 RA-LSBO 终值设计，含布局、变量、预算位置和候选 ID |
| [reward_by_seed.csv](preview/reward_by_seed.csv) | 固定候选集的 Case B 逐种子重评分。0、0.5、1 取自原归档 |

脚本将 Case B 新 A1 标为 `group=supplement`，筛选正式分析时排除此组。完整算法标为 `reference`。两组消融使用不同 A1。以 `case` 和 `arm` 联合识别，不按 A1 显示名合并。P1、P3 和 F1 的曲线起点取决于同一算例所有正式方法的最晚首次可行位置，F2 的正方向统一表示有利于完整算法。
