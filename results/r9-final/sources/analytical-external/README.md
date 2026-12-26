# 解析算例 v0.4 · 正式外部对比数据

[结果页](../../analytical20/README.md) · [逐种子数据](tables/per_seed.csv) · [检查点](tables/checkpoint.csv) · [评价回执](evidence/) · [版本信息](report.json)

7 种外部方法各 20 条轨迹，种子 530001–530020。每条轨迹共享同一种子的前 8 个观测，另计 56 次评价。共保留 7,840 次外部评价，另有 20 条冻结 RA-LSBO 参照轨迹。成功数指至少获得一次可行设计的种子数。未成功的轨迹保留全部评价，最优时间留空。

- [原归档](https://github.com/Luyi1235/RA-LSBO/tree/98fefa53d29e4d28969fd0ba52f9d843def8d397/results/r9-analytical-v04-external20-n64-1617d34f11) 提供 ArchSBO、CBOB、BE-CBO、logCEI、原版 GA（mixed_variable_ga）和 Random Search 共 6,720 次评价。上述六种方法的原始回执和检查点数据保持不变。
- [解析 SCBO v3](https://github.com/Luyi1235/RA-LSBO/tree/6d3c8bd79bfb05921b018bb388384ae101d6230a/experiments/analytical_v04_ga_scbo) 的 20 条轨迹整体替换初版 SCBO，共 1,120 次评价。该版本在初版结果可见后调整了信赖域选点，复用相同种子。运行时在该提交目录执行 `bash start.sh --run --arms scbo_local_v3 --cpus "$V04_CPUS"`，环境与启动说明见对应版本。仅纳入 SCBO 的回执与运行日志。[归档清单](evidence/scbo_local_v3.sha256) 按相对路径校验。
- code_by_arm 和 fingerprint_by_arm 标识各方法代码。initial_campaign_only、affinity.json、launch-v04.sh、preflight.csv 和 logs/ 记录初始批次的执行历史，包含被替换方法的历史预检。当前汇总跨批次，无统一运行时长。SCBO v3 运行日志在其回执压缩包内。当前结果以 tables/ 和 evidence/ 为准。

在 results/r9-final 下执行 `python audit_analytical.py` 核验所有外部回执，执行 `python rebuild.py` 重建论文统计。
