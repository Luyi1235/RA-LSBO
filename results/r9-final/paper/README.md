# RA-LSBO · R9 论文图表方案

[实验结果首页](../README.md) · [18 项文献与原图索引](literature.md) · [全部数值表](preview/tables.md) · [主结果表 PDF](preview/tables.pdf) · [LaTeX](preview/tables.tex) · [工作机复现](reproduce.md)

**正文建议放三张主图和三张表。** P1 展示外部对比和终值分布，P2 展示评价效率，P3 解释模块贡献。T1 交代协议，T2 和 T3 给出完整外部对比及正式消融数据。偏航空工程的期刊可再用 F4 展示构型，其余图作为备选排版或补充材料。图表编号为结果章节内部编号。

**正式定义保持冻结。** Case A 使用新 A1，Case B 正式消融使用旧 A1。两种干预不同，不汇总 A1 的跨算例均值或胜率。Case B 新 A1 只进补充图 S3 及带有 `supplement` 标签的数据行。所有图取自[固定 R9 归档](https://github.com/Luyi1235/RA-LSBO/tree/7dd9223554900be946aed916e1ecdcf084da427b/results/r9-final)，不增加物理评价。

## 正文建议采用的三张图

**论文主张。** 在本轮两个带有工程约束的飞行器设计任务中，RA-LSBO 在较少评价下得到更好的可行设计，最终目标的跨种子波动也较小。限制构型间的风险信息共享后，两个任务的结果均一致下降。三个结论分别用主图 P2、P1、P3 核实。

### P1 同等预算的解质量与跨种子稳定性

[矢量 PDF](preview/P1_external.pdf) · [终值与标准差](preview/N64.csv) · [逐种子数据](preview/seed_results.csv) · [LogCEI Fig. 4](https://arxiv.org/pdf/2310.20708#page=8) · [飞机 MDO Fig. 3](https://arxiv.org/pdf/2006.08434#page=8)

![外部对照的平均最佳可行目标和六个种子的终值分布](preview/P1_external.png)

上排回答同样预算下哪种方法更好。画出每条轨迹截至当次的最佳可行值，再对六条轨迹求均值。起点是各算例全部正式方法在六个种子上均已找到可行解的首次位置，分别为 N19 和 N13。初始化和未找到可行解的区间在 S1 及首次可行表中保留。下排每个符号对应一次独立种子运行，深色竖线表示均值。各列的横轴单位不同。

- **终值优势**。N64 时两个算例的均值和中位数均优于所有外部对照。与两个算例中终值均值最接近的在线 logCEI 相比，Case A 平均节省 1,642.84 Wh，Case B 平均增加 0.08110 的运输效用。每种方法分别配对，两个算例均各胜 6 次。
- **重复性**。Case A 终值的样本标准差为 208.32 Wh，四个外部对照为 323.78–969.22 Wh。Case B 为 0.03053，四个外部对照为 0.03350–0.04598。这是本次样本的离散程度，不作总体方差检验的结论。
- **分布分离**。Case A 最耗能的一次 RA-LSBO 终值仍低于四个外部对照中最低的一次终值。Case B 有跨种子重叠，应按相同种子解读。

**English caption.** External comparisons at matched evaluation budgets. The upper panels show the mean best feasible objective once all six runs of every primary method have obtained a feasible solution. The lower panels show the six final incumbents per method, with vertical bars indicating means. Symbols identify matched seeds.

### P2 达到外部方法最终水平需要多少次评价

[矢量 PDF](preview/P2_efficiency.pdf) · [每对原值与首次达标位置](preview/targets.csv) · [Case B 去奖励核对](preview/B_raw32_vs_64.csv) · [文献 5、16–18](literature.md)

![RA-LSBO 在 N32 相对四个 N64 外部对照的逐种子改善和累计达标运行数](preview/P2_efficiency.png)

**最值得在摘要中报告的补充发现。** 取已有的半预算检查点 N32，分别与四种外部算法的 N64 最佳可行目标比较。每个算例的每个种子都严格优于四个对照。下表给出先配对再平均的相对改善，正值表示节能或效用提升。最后一行在各个种子内选最强对照，通常比只与全局均值最好的单一算法比较更严格。

| 对照使用 64 次评价，RA-LSBO 使用 32 次 | Case A 节能 | Case B 效用提升 | Case A 胜/平/负 | Case B 胜/平/负 |
|---|---:|---:|---:|---:|
| 在线 logCEI | 2.084% | 3.346% | 6/0/0 | 6/0/0 |
| 混合变量 GA | 4.622% | 4.169% | 6/0/0 | 6/0/0 |
| SCBO 适配版 | 5.621% | 6.758% | 6/0/0 | 6/0/0 |
| 随机搜索 | 5.865% | 8.938% | 6/0/0 | 6/0/0 |
| **每个种子中最优的外部结果** | **1.907%** | **2.217%** | **6/0/0** | **6/0/0** |

下排将每个种子对应的四个外部 N64 结果中最好的一个设为该种子的目标值。Case A 取最小值，Case B 取最大值。沿 RA-LSBO 轨迹找首次达到或超过该水平的位置，用累计达标种子数画阶梯线，除以 6 即为经验累积分布。横轴含所有早停、拒绝及八次共享初始化，灰色是初始化，虚线为 N32。表中顺序与 T1 种子列表一致。中位数按六项的中间两项取算术平均。

| 算例 | 首次达到目标的累计评价次数 | 中位数 | 全部达标 | N32 比对应目标平均好多少 |
|---|---|---:|---:|---:|
| Case A | 18、20、16、24、24、26 | **22** | **N26** | 少耗 839.78 Wh |
| Case B | 11、20、28、31、15、30 | **24** | **N31** | 效用增加 0.03869 |

**稳健性核对。** 对 Case B 已评价可行设计改用无增升奖励的原始能效重评分，各算法在自己的预算内重新选最优。RA-LSBO 在 N32 相对同种子的最佳外部 N64 仍为 6 胜，最小差为 0.00605 kg/kWh。优化过程本身未改变，不能据此推断关闭奖励后重新训练的效果。

**适用范围。** 这是按现有检查点和外部终值作的回顾性分析。固定预算、评价达标次数和累计分布均沿用文献做法。逐种子选外部最优作为目标是本研究的比较规则，并非 COCO 标准测试集的目标或一个可运行的第五种对照。它不能说明外部算法必须用满 64 次，也不能推出墙钟时间缩短一半。每个算例只有六对种子，四种对照复用了完整算法的轨迹。P1、P2 是同一批实验的两种读法。

**English caption.** Retrospective evaluation-budget comparison. Panels (a, b) compare RA-LSBO at 32 evaluations with each baseline at 64 evaluations under matched seeds. Positive values favor RA-LSBO. Panels (c, d) count the runs that have matched or surpassed the best final baseline value for the same seed. Counts include eight initial evaluations (shaded). The dashed vertical line in the lower panels marks 32 evaluations.

### P3 哪个模块最稳定地贡献了改进

[矢量 PDF](preview/P3_ablation.pdf) · [正式消融表](preview/tables.pdf) · [逐种子差值](preview/paired_by_seed.csv) · [SCBO Fig. 5](https://proceedings.mlr.press/v130/eriksson21a/eriksson21a.pdf#page=8)

![正式消融的收敛轨迹及相同种子下相对完整算法的终值差异](preview/P3_ablation.png)

上排以 P1 相同的预算口径画完整算法与三项消融。下排按种子画 N64 的差值，正值有利于完整算法。深色短线为均值，W/L 为完整算法的胜负次数，本组无平局。完整算法对三种正式消融的终值均值均占优，两个算例的样本标准差也分别最小。

**重点讨论 A2。** 把风险模型限制在各构型分支内部后，Case A 平均多耗 1,149.89 Wh，Case B 平均效用下降 0.04363。完整算法相对 A2 的平均配对改善分别为 2.578% 和 2.487%，两个算例均为六对同向。这个受控比较直接支持跨构型风险共享的作用。A1、A3 的差值存在换向，保留全部点与胜负，结合 T3 解释。A1 定义见 T1。

**English caption.** Ablation study with six matched seeds per case. Top panels show mean best feasible objectives. Bottom panels show paired differences at 64 evaluations, oriented so that positive values favor RA-LSBO. A2 restricts risk learning to individual architecture branches. A1 uses complete observations only in Case A and omits partial energy values while retaining verified events in Case B.

## 一、论文要回答的六个问题

| 科学问题 | 首选证据 | 可以支持的论点 | 需要保留的限制 |
|---|---|---|---|
| 同样的评价预算能否得到更好的可行设计 | P1、T2 | 两个算例 N64 对每个外部方法均为 6 胜 0 平 0 负。相对最接近的在线 logCEI，平均逐种子改善为 3.716% 和 4.669% | Case A 在 N16 仍有一次运行无可行解，不能说从冷启动起全面领先 |
| 能否更早达到同一质量水平 | P2 | N32 已逐种子超过全部外部 N64 结果 | 回顾性参考目标。只讨论评价成本 |
| 跨构型风险共享是否有贡献 | P3、T3 | 两个算例对 A2 都是 6 胜，平均配对改善 2.578% 和 2.487%，是本轮方向最一致的模块证据 | 单个种子上的优势可很小。Case A 种子 230003 仅差 6.63 Wh。A2 结果不能单独证明风险预测更准 |
| 不完整评价信息的作用体现在哪里 | T3、F3、补充 S3 | Case A 完整算法和新 A1 的自主能量早停为 2 与 11 次。Case B 完整算法和旧 A1 为 12 与 16 次 | Case B 正式 A1 只屏蔽截断能量数值，仍保留事件。不能拿补充实验的 71 次早停替换 16 次 |
| 任务到达分类头的收益是否稳定 | P3、S1、T3 | Case B 对 A3 为 5 胜 1 负。Case A 完整算法的样本标准差较小，但只赢 2 次 | Case A 种子 130363 节省 2,273.13 Wh，影响均值。保留全部六个种子。若仅看其余五个，A3 平均少耗 274.78 Wh |
| 结论是否由奖励项或单一构型驱动 | F4、S2、设计表 | Case B 去掉奖励后对所有外部方法仍各赢六次；不同种子出现三类最终布局 | 同一批设计重评分不能代替重新优化。两个算例共享飞机模型，不代表跨机型泛化 |

## 二、T1 评价协议表

建议放在结果节前，避免读者从曲线推测实验口径。下表可直接作为 T1 的内容。

| 项目 | Case A | Case B |
|---|---|---|
| 目标 | 固定载荷 41 kg，最小化任务储能消耗，表为 Wh，图为 kWh | 最大化运输效用。另报不含低速增升奖励的最佳原始能效 kg/kWh |
| 预算与重复 | 6 个配对种子，每个种子 8 个共享初始点 + 56 次自主评价 | 相同预算与种子编号，每个算例独立分析 |
| 检查点 | N16、N32、N48、N64。N64 为主要终点 | 相同。前期节点用于描述收敛过程 |
| 外部对照 | 在线 logCEI、混合变量 GA、适配版 SCBO、随机搜索 | 同左，沿用工作机完整算法和初始评价 |
| 正式 A1 | A1-new，仅从完整评价学习，完整但违反约束的设计也参与学习 | A1-old，去掉截断能量数值，保留已验证的截断事件 |
| 正式 A2、A3 | A2 将风险学习限制在构型分支内，A3 关闭任务到达分类头 | 同左 |
| 工程调度 | 47,000 Wh 端侧能量调度上限 | 同左 |
| 复用与核算 | 48 次共享初始 + 8 × 336 次自主，共 2,736 次 | 正式工作机消融 1,392 次，外部新增 1,344 次。新 A1 另加 336 次，仅作补充 |

种子为 104729、130363、155921、196613、230003、262147。两张结果表中的 RA-LSBO 是同一算例内复用的同一批轨迹。12 次资格检查不计入比较。Case B 的参考轨迹取自工作机，跨机器的时间和求解差异未单独标定。SCBO* 的星号表示使用项目适配版，**不表示统计显著性**。

实现依据见[服务器协议](https://github.com/Luyi1235/RA-LSBO/blob/60d3d4ef8a609570c86dbb45b77642a6c0e1e701/experiments/x57_arch/SERVER_R9.md)、[风险模块开关](https://github.com/Luyi1235/RA-LSBO/blob/60d3d4ef8a609570c86dbb45b77642a6c0e1e701/experiments/x57_arch/r4_policy.py)、[调度早停代码](https://github.com/Luyi1235/RA-LSBO/blob/60d3d4ef8a609570c86dbb45b77642a6c0e1e701/ra_lsbo/x57_energy_stop.py)及[工作机补充协议](../case-b-ablation-new-a1/README.md)。

## 三、指标与统计口径

1. **最佳可行目标值**。对每个种子、每个算法，在前 N 次评价中筛选 `completed_usable`，Case A 取最小值，Case B 取最大值。先各自取最优，再在六个种子间平均。N64 报均值、样本标准差和中位数。该口径对应[文献 1–3、5](literature.md)。不对所有可行设计求平均，也不把六次运行中的单次最好值作为算法主成绩。
2. **首次可行评价序号与可行运行数**。无可行解时目标留空，已存在可行解时新的早停或违规评价不会刷新最优值。N16 整体均值若缺少种子则留空；配对表另外报告双方都有解的配对数。Case A 的 RA-LSBO 和随机搜索为 5/6，其余为 6/6；Case B 全部为 6/6。详见[首次可行表](preview/tables.md#first-feasible-evaluation)。
3. **配对差与相对改善**。同种子下，Case A 取对照值减完整算法值，Case B 取完整算法值减对照值。正值统一有利于 RA-LSBO。F2 使用有量纲的差值。表中相对改善先用各自差值除以该种子的对照目标，再乘 100%，最后平均。原始表中 Case A 差值单位为 Wh。比例是描述性辅助量，主结果始终保留物理值。仅对有共同可行结果的种子配对，零差记平。
4. **可行评价率和能量早停率**。对每个种子，分母固定为 N9–64 的 56 次。分子分别为 `completed_usable` 和 `engineering_energy_stop` 的次数。两者不互补，另外有完整但违规、数值不收敛或物理拒绝。所有评价均占用预算。六个种子的等权平均等于合并次数除以 336。依据见[文献 6–9](literature.md)。
5. **样本单位与统计推断**。每个算例的重复单位是六个种子。主要证据为原始效应大小、离散程度和方向。若需要推断，附录给出 N64 配对差的双侧精确符号检验及 Holm 校正，见[文献 13–15](literature.md)。各算例的四个外部对照、三个正式消融分别组成检验族。不对每个预算节点轮流寻找显著性，不将 336 次相关评价作为独立样本。

**推断边界。** 这是结果已知后的探索性分析。精确符号检验假定不同种子对相互独立，零假设下非平局的正负概率相同。六对全胜时双侧未校正 p = 0.03125。外部四项校正后均为 0.125，A2 在各自消融族内均为 0.09375。没有一项达到校正后的 0.05。论文宜写“在六个配对种子中方向一致”。缺少显著性也不能推出等效。详见[配对统计](preview/contrasts.csv)。

**物理判定。** 47,000 Wh 针对端侧能量调度，Case A 画的是任务储能消耗。不能在图上把 47 kWh 画成储能目标的可行性分界线。采用归档状态，不依据目标值重新判定，不为早停补 47 kWh、零值或惩罚分。Case A 的 SCBO 有 1 次数值不收敛，Case B 完整算法有 1 次物理拒绝，两次均保留并单列。

## 四、备选排版、工程图与主结果表

如正文采用 P1–P3，F1 和 F2 可作为备选布局，无需重复刊登。F3 可放入附录解释约束和早停，F4 适合在工程讨论中使用。T2 和 T3 仍放在正文。

### F1 预算与最佳可行值

[矢量 PDF](preview/F1_convergence.pdf) · [数值](preview/checkpoints.csv) · [LogCEI 原图 Fig. 4](https://arxiv.org/pdf/2310.20708#page=8) · [SCBO 消融原图 Fig. 5](https://proceedings.mlr.press/v130/eriksson21a/eriksson21a.pdf#page=8)

![外部对比与消融的四幅最佳可行值收敛曲线](preview/F1_convergence.png)

- 上排是外部对比，下排是正式消融。左列 Case A 越低越好，右列 Case B 越高越好。每次实际评价对应一次台阶，不平滑、不插值。相同方法采用一致颜色、线型和标记。纵轴按面板取值，不能从不同面板的斜率直接判断收益大小。
- 从整个算例的所有正式方法都达到六条可行轨迹的最早时刻开始，Case A 为 N19，Case B 为 N13。这样同列的两幅图在相同预算上比较。完整早期轨迹见 S1，N16 的覆盖见补充表。首页旧版概览图从 N20 起，两者取自相同台账。
- 多组阴影会遮挡接近的曲线，主图只画均值。六个种子的波动在 F2、S1 和结果表中单独保留。若版面拆图，按上下两排拆为“外部”和“消融”，横轴与图例不变。

**English caption.** Mean best feasible objective versus cumulative evaluations for external comparisons (a, b) and ablations (c, d). Curves start when all six runs of all primary methods have obtained a feasible design in the corresponding case. Lower energy is better in Case A, and higher utility is better in Case B.

### F2 逐种子配对差值

[矢量 PDF](preview/F2_paired.pdf) · [逐点数据](preview/paired_by_seed.csv) · [配对数据作图原则 Fig. 2](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002128#pbio-1002128-g002)

![相同种子下完整算法相对各对照组的绝对差值](preview/F2_paired.png)

每个符号代表相同初始化下的一对运行，竖向错位仅防止遮挡。虚线为零，黑色短线是六个差值的均值。右侧有利于完整算法。靠近零线的点按原始数据计胜负，例如 Case A 对 A2 的最小差为 0.00663 kWh，对 A3 有一个差值为 −0.00893 kWh。不要人为设置“近似平局”的阈值。

**English caption.** Paired differences in the best feasible objective at 64 evaluations. Positive differences favor RA-LSBO in both cases. Each symbol represents one matched seed. Short vertical bars show the mean difference and dashed lines denote zero.

### T2 外部对比与 T3 正式消融

[两表预览 PDF](preview/tables.pdf) · [可编辑 LaTeX](preview/tables.tex) · [完整数字](preview/tables.md) · [可再分析的 N64 统计](preview/N64.csv)

T2 以 Case A、Case B 分块，各列完整算法及四个外部对照。T3 同样分块，各列完整算法及三个正式消融。固定列为均值、样本标准差、中位数、胜/平/负、平均配对改善、可行次数和能量早停次数。版面不足可将最后两列移到 F3 附表。正文优先引用以下原始差值。

| 比较 | Case A 平均节省 Wh | Case A 胜/平/负 | Case B 平均效用增加 | Case B 胜/平/负 |
|---|---:|---:|---:|---:|
| 在线 logCEI | 1,642.84 | 6/0/0 | 0.08110 | 6/0/0 |
| 混合变量 GA | 2,833.25 | 6/0/0 | 0.09451 | 6/0/0 |
| SCBO 适配版 | 3,304.24 | 6/0/0 | 0.13679 | 6/0/0 |
| 随机搜索 | 3,416.44 | 6/0/0 | 0.17039 | 6/0/0 |
| A1，A 用新定义，B 用旧定义 | 517.89 | 4/0/2 | 0.00218 | 3/0/3 |
| A2 | 1,149.89 | 6/0/0 | 0.04363 | 6/0/0 |
| A3 | 149.87 | 2/0/4 | 0.00947 | 5/0/1 |

### F3 自主评价的可行率与能量早停率

[矢量 PDF](preview/F3_outcomes.pdf) · [逐种子次数与比例](preview/seed_results.csv) · [Gardner 等 Table 1](https://proceedings.mlr.press/v32/gardner14.pdf#page=5) · [Guidetti 等 Table III](https://www.research-collection.ethz.ch/server/api/core/bitstreams/4128b026-6e97-42de-9b85-81b9743d0325/content#page=8)

![两个算例中各方法的可行评价率与能量早停率](preview/F3_outcomes.png)

每行六个灰点、极差线、均值菱形和均值数字。线段是实际最小值至最大值，不是置信区间。两列分别比较可行率和能量早停率，上下算例同列共用刻度。

Case A 中 GA 的自主可行设计有 272 个，略多于 RA-LSBO 的 270 个，最终平均能耗却高出约 2,833 Wh。Case B 中 GA 的早停有 7 次，少于完整算法的 12 次。应把优质可行解的发现与过程约束分开解释，不能写成每项指标均最优。早停减少也不直接等于节省计算时间。

**English caption.** Feasible evaluation fractions and energy-stop fractions over 56 post-initial evaluations per seed. Points denote individual runs, line segments span the observed ranges, and diamonds show means. Other outcomes include completed constraint violations and numerical or physical rejections.

### F4 最终设计的工程解释

[矢量 PDF](preview/F4_geometry.pdf) · [设计与候选编号](preview/geometry.csv) · [设计表](preview/tables.md#ra-lsbo-designs-at-n64) · [飞机 MDO 平行坐标原图 Figs. 4–5](https://arxiv.org/pdf/2006.08434#page=10)

![两个算例每个种子的最终可行最优设计平行坐标](preview/F4_geometry.png)

每条线代表 RA-LSBO 一个种子的 N64 最佳可行设计。只画全体设计共有的八个变量。每根轴按归档物理上下界线性定位，端点显示真实数值。Case A 翼面积范围为 9–17 m²，Case B 为 9.5–14 m²。类别布局放在设计表，未激活的条件变量不填零。Kink progress 为弦长插值参数，不是展向站位。

Case A 六个最终解都采用前缘分布式推进。Case B 有 1 个翼尖推进、3 个翼尖加辅助增升、2 个前缘分布式推进，六个载荷均约为 82 kg。结论只限本轮设计空间及模型。工程验证若需要三视图或任务剖面，按候选编号回取对应设计，不能把不同种子的最优变量拼接成一架飞机。

**English caption.** Parallel coordinates of the best feasible RA-LSBO design from each seed at the final budget. Axis endpoints show the physical bounds of each variable in each case. Only variables active in every selected design are included.

## 五、补充材料

### S1 全预算逐种子轨迹及首次可行表

[矢量 PDF](preview/S1_individual.pdf) · [首次可行表](preview/tables.md#first-feasible-evaluation) · [参考原图 Fig. 4](https://publications.rwth-aachen.de/record/985397/files/985397.pdf#page=8)

![外部算法和正式消融在六个种子上的全预算轨迹](preview/S1_individual.png)

灰线从每条轨迹首次可行时出现，青色均值线从该方法六条轨迹都可行时出现。虚线为 N8。Case A 种子 130363 直到 N19 才让完整算法获得首个可行设计，A1、A2、A3 在 N9 就已找到。六个种子中两个算例分别已有五个在共享初始化阶段得到可行解，首次可行的区分度有限，因此只列表。

### S2 Case B 奖励权重敏感性

[矢量 PDF](preview/S2_reward.pdf) · [逐种子重评分](preview/reward_by_seed.csv) · [精确均值](preview/tables.md#case-b-reward-sensitivity)

![外部算法和正式消融的原始能效与奖励权重敏感性](preview/S2_reward.png)

用存档的 0、0.5、1 三种权重，对同一批已评价的可行设计分别重新取最大值，包含共享初始点。权重为零时列出 kg/kWh，权重为一时恢复正式运输效用。连线仅连接三个已计算情景，不预测中间权重。这个检查只使用既有目标和能效。

不含奖励时，RA-LSBO 与在线 logCEI 的原始能效均值为 1.816009 和 1.734000 kg/kWh，完整算法对四个外部对照仍分别为 6 胜。旧 A1 均值为 1.816146 kg/kWh，略高于完整算法。**外部比较对这一重评分较稳健，旧 A1 与完整算法的均值次序则改变。** 若审稿人关注奖励项，可将 S2 或其数值表移到正文。

### S3 Case B 新 A1 补充实验

[矢量 PDF](preview/S3_caseB_supplement.pdf) · [补充实验原始页面](../case-b-ablation-new-a1/README.md)

![Case B 完整算法、新旧 A1 的全部自主评价事件](preview/S3_caseB_supplement.png)

每格表示一次真实评价状态，显示全部六个种子。新 A1、旧 A1、完整算法分别早停 71、16、12 次。新 A1 的 68 次早停集中在两个种子，其中 262147 最后连续 28 次早停。新 A1 最终效用均值 1.83065 略高于完整算法的 1.82723，双方各胜三次。该图是对搜索过程的事后诊断，不能替代正式消融，也不能证明更少早停一定带来更高终值。

## 六、不建议采用的指标

- 不知道全局最优值，不报告由本轮冠军充当真值的 simple regret。两个任务分别是单目标，不使用超体积、IGD 或综合得分。
- 不用六个点拟合平滑概率密度，不用最佳种子替代分布。避免对同一轨迹的四个检查点重复计权。
- 不将可行率、目标值和早停率加权求和，不按结果事后挑选成功阈值。当前图表不能证明模型概率校准更好，也不支持跨硬件耗时加速的结论。

[返回数值表](preview/tables.md) · [查看生成脚本与复现步骤](reproduce.md)
