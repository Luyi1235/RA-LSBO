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
