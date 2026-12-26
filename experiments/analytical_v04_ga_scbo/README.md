# 解析算例 v0.4 · GA 单参数复核 v4

本分支只运行 GA-SBX-RI v4。[前一轮代码及统计](https://github.com/Luyi1235/RA-LSBO/tree/6d3c8bd79bfb05921b018bb388384ae101d6230a/experiments/analytical_v04_ga_scbo) 保留 v3 的原始运行入口。SCBO、X-57、RA-LSBO 以及冻结的解析模型均保持原样。

## 事先固定的本轮设置

针对 v3 遗传子代在后期集中到既有设计附近的现象，只调整连续变量多项式变异的分布指数，从 20 降到 5，使较大步长出现的概率增加。固定这一组配置，无参数扫描。SBX 交叉的分布指数仍为 15，连续变异概率仍为 1/d。沿用 v3 的父母选择、类别变异、精英保留与每代一个计费随机移民。每代 7 个遗传子代和 1 个随机移民，7 代。20 个原始种子各新增 56 次评价，合计 1,120 次。工程预筛和早停协议不变。

主比较为 N64 最佳可行时间的均值、样本标准差和成功数，另按相同种子比较 v3、原版 GA、普通 GA-SBX 和随机搜索。正差表示 v4 较慢。无可行解时不填目标值，成对统计只取共同成功的种子。本轮基于已有结果作事后敏感性分析，不作为独立验证，不能据此择优拼接各个种子或替换正式结果。

## 重现

检出本目录、同级 analytical_v04_external 及 results/r9-final/analytical-v04。保持 LF 行尾，使用 Linux、Python 3.12、g++、taskset、sha256sum，复用原解析实验主环境即可。依赖版本 numpy 2.2.6、scipy 1.15.3、scikit-learn 1.6.1、pymoo 0.6.1.5。以下命令在本目录执行。V04_CPUS 填入可用的逻辑 CPU 编号，以逗号分隔，每个物理核心选一个。

```bash
export R9_EXTERNAL="$(command -v python)"
export V04_V4_RUNS="$HOME/ra-analytical-ga-pm-v4"
bash start.sh --plan
bash start.sh --check --cpus "${V04_CPUS:?set reserved CPU IDs}"
bash start.sh --run --cpus "$V04_CPUS"
bash start.sh --summarize
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$R9_EXTERNAL" -B tests/test_revision.py -v
```

使用独立输出目录。--check 仅作首批提案。--run 可加 --until 16 等检查点，原命令可续跑。发现未结算的 pending.json 时隔离并核查，禁止直接删除后补算。--summarize 读取回执，验证摘要链、N8、预算、工程预筛、重复点、GA 批次、移民名额和变异指数，写出 tables/mean_sd_ga_sbx_ri_v4.csv。tables/checkpoint.csv 沿用原版的补充描述统计。测试覆盖重复运行、变异参数、损坏回执和未结算派发保护。

使用原始归档的 tables/per_seed.csv（原始字节，保留行尾）执行 `python tests/compare.py /path/to/per_seed.csv` 可复核 [N64 配对表](validation/v4/comparison.csv)。表中正时间差表示当前方法较慢，负值表示较快。胜负基于双方均获得可行解的种子，平局容差为 1e-8 秒。只作描述性分析。


原始对照文件见 [per_seed.csv](https://github.com/Luyi1235/RA-LSBO/blob/98fefa53d29e4d28969fd0ba52f9d843def8d397/results/r9-analytical-v04-external20-n64-1617d34f11/tables/per_seed.csv)。

## 运行与复核结果

[运行前固定代码](https://github.com/Luyi1235/RA-LSBO/tree/f9019cc962674f59b6f9785d8a76c495da7f859b/experiments/analytical_v04_ga_scbo) · [检查点](validation/v4/mean_sd.csv) · [逐种子](validation/v4/per_seed.csv) · [N64 配对](validation/v4/comparison.csv) · [进度](validation/v4/progress.csv)

20 条轨迹都达到 N64，1,120 次新增评价全部通过回执核验，零隔离，零待结算。四项测试通过，包含使用现有记录重演 N9–N16 和损坏回执检验。N32 时全部种子已有可行解。

| 对照方法 | 成功数 | N64 时间均值 ± 样本标准差，min | v4 胜/平/负 | v4 减对照的配对平均差，s |
|---|---:|---:|---:|---:|
| GA-SBX-RI v4 | 20/20 | 49.9325 ± 1.9128 | — | — |
| GA-SBX-RI v3 | 20/20 | 50.3161 ± 1.6959 | 10/2/8 | −23.02 |
| GA-SBX v2 | 20/20 | 50.7652 ± 2.7566 | 12/0/8 | −49.97 |
| 原始 GA | 18/20 | 49.7908 ± 1.7091 | 9/0/9 | +3.57 |
| Random Search | 20/20 | 49.7490 ± 1.2679 | 10/1/9 | +11.01 |

原始 GA 一行只对 18 对共同成功的种子计算时间差。各组均值保留该组全部成功种子。v4 相比 v3 的平均任务时间降低，标准差增大。530001、530004 两个种子的改善分别约 191 秒和 279 秒，合计超过全组净改善的 460 秒，逐种子优势并不稳定。与随机搜索的胜负接近，均值仍偏高。

[步长核查](validation/v4/step_check.csv) 逐一比对两个版本的全部 140 个随机移民，设计和原始评价相同。对每代 140 个遗传子代，使用 9 个始终激活的归一化连续坐标，计算到本种子此前所有已评价点的最小欧氏距离。第七代距离中位数从 0.0406 增至 0.0742，主动评价可行数从 721/1120 降至 686/1120。该距离仅作实现诊断。复核命令为 `python tests/check_steps.py FROZEN_ROOT V3_RUNS V4_RUNS`，参数依次为冻结算例目录和两次运行输出根目录。
