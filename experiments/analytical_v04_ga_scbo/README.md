# 解析算例 v0.4 的 GA 和 SCBO 补充验证

本目录只适用于简化电动飞机解析模型，独立于 X-57。基于 [原始外部比较代码](../analytical_v04_external/README.md) 和 [冻结模型](../../results/r9-final/analytical-v04/README.md)。两项改动针对原结果中观察到的问题，使用原来的种子复查，属于事后敏感性分析。保留原始比较与所有种子，不能按排名择优合并两版。

当前入口为 v3，运行 GA-SBX-RI 和 SCBO local。可使用 [v2 固定提交](https://github.com/Luyi1235/RA-LSBO/tree/d2d1c716d30a9ff02293fea5178a16fb9f58422b/experiments/analytical_v04_ga_scbo) 独立复现常规 GA-SBX 和第一版局部 SCBO。两个版本各自跑完 20 个种子，结果相关，不能合并算作 40 个独立种子。

## 评价协议

- 两种方法各 20 条轨迹，种子 530001–530020，各自复用同种子的 N1–N8，再评价 56 个不同的设计。共新增 2,240 次任务评价。N16、N32、N48、N64 输出检查点。预筛只调用共同的工程筛选器。提前超能量也计费，保留违约证据，任务时间缺失。算法不访问其他方法的后续评价。
- 主要读数为成功种子上的最佳可行任务时间均值 ± 样本标准差，单位 min，越低越好。单列成功数、N9–N64 可行评价数。原版 GA 仅 18 条成功，比较时间差时取双方均成功的同种子，失败保留在成功率中。
- GA 使用 8 个体、每代 8 个新设计、至多 2 个上代精英、7 代。二元锦标赛选出不同的父母。可行性、目标与区间违约规则沿用原版，等适应度随机打破平局。离散量均匀交叉，逐维以 0.2 概率从合法类别中重抽。连续量使用 pymoo 0.6.1.5 的 SBX（概率 0.9、逐变量 0.5、η=15）和多项式变异（逐变量 1/d、η=20，d 为活动连续维数）。只从激活的父母继承，两个亲本均无该属性时均匀初始化。每条轨迹由独立进程执行。
- v2 全部 8 个新设计通过遗传算子生成。v3 用第 8 个评价名额引入一个独立、均匀且通过预筛的新个体，计入预算并保留到下一代。上代两个精英与 7 个遗传子代按适应度保留 7 个。每条轨迹共 49 个遗传子代与 7 个随机移民。此举针对测得的多样性下降，采用最小的固定非零移民数量。需明确标记 GA-SBX-RI，避免与普通 GA 混用。方法背景见 [随机移民策略](https://doi.org/10.1162/evco.2008.16.3.385)，该文讨论动态环境，本算例仅借鉴保持多样性的思路。
- SCBO adapted 从局部盒内直接用扰动 Sobol 序列构造 512 个合格、唯一、未评价的候选。共同激活的连续变量使用原归一化半径。类别无序，允许至多改变一项，改变概率等于当前半径，均匀选择变量和不同类别。新激活量在全区间采样。已有可行解时以最短已观测可行时间对应的点为中心。v3 在所有评价均提前中止、违约区间相同时，按种子和当前观测数在并列点中均匀抽取中心，避免固定选择第一个点。v2 在此时按原始次序取首个并列点。其他情况沿用旧版中心选择。保留原版的半径更新、目标 GP、联合概率分类器和伯努利可行性抽样。局部池不满或越界则隔离，禁止退回全局池。每步记录中心、半径、局部候选数和类别邻居数。混合变量邻域与删失约束处理属于本项目适配，应标注 SCBO adapted。此验证同时改变候选生成和类别邻域，不能单独归因。
- 算子参考 [pymoo GA](https://pymoo.org/api/algorithms.html)、[混合变量方法](https://pymoo.org/customization/mixed.html) 和 [BoTorch SCBO 的域内采样](https://botorch.org/docs/tutorials/scalable_constrained_bo)。参考实现仅作为设计依据。

## 重现

检出本目录、同级 analytical_v04_external 及 results/r9-final/analytical-v04。保持 LF 行尾，使用 Linux、Python 3.12、g++、taskset、sha256sum，复用原解析实验主环境即可。依赖版本 numpy 2.2.6、scipy 1.15.3、scikit-learn 1.6.1、pymoo 0.6.1.5。以下命令在本目录执行。V04_CPUS 填入可用的逻辑 CPU 编号，以逗号分隔，每个物理核心选一个。

```bash
export R9_EXTERNAL="$(command -v python)"
export V04_V3_RUNS="$HOME/ra-analytical-ga-scbo-v3"
bash start.sh --plan
bash start.sh --check --cpus "${V04_CPUS:?set reserved CPU IDs}"
bash start.sh --run --cpus "$V04_CPUS"
bash start.sh --summarize
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$R9_EXTERNAL" -B tests/test_revision.py -v
```

使用独立输出目录。--check 仅作首批提案。--run 可加 --until 16 等检查点，原命令可续跑。发现未结算的 pending.json 时隔离并核查，禁止直接删除后补算。--summarize 读取回执，验证摘要链、N8、预算、工程预筛、重复点、GA 批次和 SCBO 的实际选点边界，写出 tables/mean_sd_ga_sbx_ri_v3_scbo_local_v3.csv。tables/checkpoint.csv 沿用原版的补充描述统计。测试覆盖重复运行、最小半径、损坏回执和未结算派发保护。

使用原始归档的 tables/per_seed.csv（原始字节，保留行尾）执行 `python tests/compare.py /path/to/per_seed.csv` 可复核 [N64 配对表](validation/comparison.csv)。表中正时间差表示当前方法较慢，负值表示较快。胜负基于双方均获得可行解的种子，平局容差为 1e-8 秒。只作描述性分析。

## 本地复核 v2

[统计表](validation/v2/mean_sd.csv) · [逐种子](validation/v2/per_seed.csv) · [进度核查](validation/v2/progress.csv)

40 条 N64，2,240 张新增回执，无隔离。GA-SBX 成功 20/20，50.7652 ± 2.7566 min，与随机搜索各胜 10 次。末代前六维归一化坐标的组内标准差（各维、种子等权）为 0.0491，原版 0.0507。SCBO local 成功 19/20，48.3427 ± 1.4178 min，在共同成功的 19 对中相对随机搜索 17 胜 2 负。530007 全程提前中止，56 步固定同一中心。原始对照来自[初版逐种子表](https://github.com/Luyi1235/RA-LSBO/blob/98fefa53d29e4d28969fd0ba52f9d843def8d397/results/r9-analytical-v04-external20-n64-1617d34f11/tables/per_seed.csv)。本页保留开发验证，不覆盖论文主表。

## 本地复核 v3

[统计表](validation/v3/mean_sd.csv) · [逐种子](validation/v3/per_seed.csv) · [进度核查](validation/v3/progress.csv)

40 条轨迹均到达 N64，2,240 次新增任务评价，无隔离、无待结算。两轮合计 4,480 次新增评价。五项测试通过，包括从已有回执重演 N9–N16，不产生额外任务调用。

| 方法 | N64 成功数 | 最短可行任务时间，min | 对随机搜索胜/平/负 | 较随机搜索的配对平均差，s |
|---|---:|---:|---:|---:|
| GA-SBX-RI | 20/20 | 50.3161 ± 1.6959 | 10/0/10 | +34.03 |
| SCBO local adapted | 19/20 | 48.4397 ± 1.4919 | 16/0/3 | −84.82 |
| Random Search，原始归档 | 20/20 | 49.7490 ± 1.2679 | — | — |

GA-SBX-RI 的末代前六维离散程度为 0.1385，平均覆盖 31.25 种离散变量组合。530007 和 530015 分别在 N18、N17 首次可行。与原版 GA 共同成功的 18 对中，5 胜 13 负，平均慢 34.75 秒。成功率和采样多样性提升，最终性能仍有局限。

SCBO local 的 1,120 次选点均通过边界复核。与原版 SCBO 共同成功的 19 对中，15 胜 4 负，平均快 96.47 秒。530007 的 56 次主动评价使用 30 个不同中心，仍全部中止。两版局部 SCBO 的 19 个有效结果中 18 对持平、1 对 v3 更慢。中心平局修正消除了按记录次序固定取点的行为，未提升成功率。

上述结果仅用于开发与复核。若写入论文，应同时报告版本差异、成功率及失败处理，保留初版结果，说明使用同一批种子进行事后检查。X-57 沿用旧版协议。
