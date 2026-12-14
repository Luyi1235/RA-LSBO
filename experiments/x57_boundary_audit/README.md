# X-57 Case A · 最优解与失速边界的关系

分析使用 [Direct 和 Residual](https://github.com/Luyi1235/RA-LSBO/tree/f01a6f89b3ee10d56b0c35aa99c7a89b7dca24df/results/x57-multirisk-c97fa131ca) 及 [Precommit 和 Adaptive](https://github.com/Luyi1235/RA-LSBO/tree/8af53daf10ae791e58013e0a7a2c0875b2061f8e/results/x57-lookahead-online-33eada1b72) 的六个配对开发种子，复用 ce3b3cfc 共享前缀。不调用 RCAIDE，不改动任何算法或工程限值。结果只描述已有路径。24 条轨迹共享初始设计，不能当成 24 个独立种子。

## 主要结果

- 24 个第 64 次最佳可行设计中，22 个的等效失速速度距 31.4 m/s 上限不超过 0.1 m/s。该距离中位数为 0.0305 m/s。仅有 2 个在选点时的预测失速满足概率低于 0.5。0.1 m/s 是事后描述尺度，不能视为网格误差界、适航裕度或建议阈值。
- 21 条轨迹的最终最佳完整离散组合在各自前 32 次中未被实际评价。在 11 条轨迹上，最终最佳组合此前已出现过能耗更低、只违反失速约束的设计。两项统计的时间窗口不同。离散组合包含推进布局、推进器数量、机翼翼型、桨叶数和翼梢小翼开关。
- 第 33 至 64 次，逐步对照当时已知的最佳可行解。每次刷新纪录，将能耗降幅依新旧纪录的离散组合是否不同分别相加。两部分之和等于第 32 次至第 64 次的最佳可行能耗降幅。切换组合的改进可能同时依赖连续变量，并非构型变化的因果效应。
- Direct 六个种子的跨组合累计降幅都大于对应的 Residual。后期靠近边界的可行观测数却只有 35 次，Residual 有 69 次。比较新旧纪录不需要先挑出赢家构型。
- 另将各个种子的 Direct 最终组合用于回看局部优化记录。这里刻意选了对照臂的事后赢家，有选择偏差。未送入局部优化不能推断该组合未进入过原始池，也不能推断如果选它就一定改善结果。

## 数据字段与复核

trajectories.csv 每行是一个种子与一个方法。best_slack_mps 是 31.4 减该次数字模型给出的等效失速速度。best_predicted_stall_pass 在真实评价之前计算。earlier_cheaper_stall_only_same_branch 包含比该轨迹最终最佳可行设计能耗更低、同组合且仅失速违约的更早记录序号。late_ 表示第 33 至 64 次。late_near_usable 使用上述 0.1 m/s 尺度，late_local_twice 统计含两条局部搜索报告的步数。late_switch_gain_Wh 是跨组合的累计降幅，late_gain_Wh 是全部累计降幅。summary.json 的 late_ 字段按轨迹求和，如需平均降幅请除以 n。

在包含 audit.py 所列三个历史结果提交的项目克隆中，使用已装好项目依赖的 Python，从仓库根目录运行下行即可在新的输出目录复核。

```powershell
python -B .\experiments\x57_boundary_audit\audit.py .\audit-output
```
