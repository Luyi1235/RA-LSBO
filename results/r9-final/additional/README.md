# 单独保留的外部实验

[结果页](../README.md) · [正文六方法](../external6/README.md) · [分表前的完整归档](https://github.com/Luyi1235/RA-LSBO/tree/6084dd9605dcc2a2e3a5d723b3be361ce1ca0e6a/results/r9-final)

2026-12-27 按研究问题与基线类型选定正文六方法。下列数据按算法独立保留，不并入正文统计或作图。状态依据已收到的归档，服务器进度以运行记录为准。

| 方法 | 解析 v0.4 | X-57 Case A | X-57 Case B | 取数 |
|---|---:|---:|---:|---|
| SCBO | 20 条 N64 | 20 条 N64 | 20 条 N64 | [N64](SCBO/n64.csv) · [统计](SCBO/summary.csv) · [逐种子](SCBO/per_seed.csv) |
| BE-CBO | 20 条 N64 | 待归档 | 待归档 | [N64](BE-CBO/n64.csv) · [统计](BE-CBO/summary.csv) · [逐种子](BE-CBO/per_seed.csv) |

每条完整轨迹含 8 次共享初始化和 56 次在线评价。这里的轨迹数按到达 N64 统计。分表保留来源算法标识、原始结果和配对列，沿用相应算例的 RA-LSBO 参照。未归档的两组没有占位成绩。

## SCBO

解析算例采用 [local v3](https://github.com/Luyi1235/RA-LSBO/blob/6d3c8bd79bfb05921b018bb388384ae101d6230a/experiments/analytical_v04_ga_scbo/README.md)，在查看初版实验后调整了局部候选生成，保留该版本全部种子。530007 到 N64 仍未取得可行解。X-57 沿用 scbo_screened_online。

[解析回执](../sources/analytical-external/evidence/scbo_local_v3.tar.gz) · [解析回退](SCBO/analytical_v04_fallbacks.csv) · [X-57 来源](../sources/reference/) · [含 N8 的检查点](SCBO/x57_checkpoints.csv) · [X-57 配对](SCBO/x57_paired.csv) · [配对汇总](SCBO/x57_pair_summary.csv)

## BE-CBO

解析算例有 20 个成功种子。外层随机选点共 526 次，其中 520 次因 100 次连续拒绝，6 次因尚无可行样本。X-57 两案后续结果沿用本目录单独归档，正文使用固定名单。

[解析回执](../sources/analytical-external/evidence/becbo.tar.gz) · [解析回退](BE-CBO/analytical_v04_fallbacks.csv) · [原始版本清单](../sources/versions.json)

## 来源及历史图

原始来源目录保留完整批次。按算法拆分后的统计文件可通过[复算程序](../rebuild.py)和[解析审计](../audit_analytical.py)生成。[历史解析图及绘图输入](../plots/analytical-v04/)保持原有范围。
