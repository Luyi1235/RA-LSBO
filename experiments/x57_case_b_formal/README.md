# X-57 Case B · 运输能效正式对比

本目录继承 [Case B 物理定义](../x57_case_b_transport/) 和 [Direct](../x57_multirisk/) 的联合搜索。资格试验结果不作为训练数据或启动依赖。6 个随机种子用于算法重复，不能解释为 6 架独立验证过的真实飞机。

## 运行

在 Windows 干净工作树根目录使用已配置的 Rcaide_vsp 和 D:/RA-LSBO/x57-baseline-py311/Scripts/python.exe。原物理目录为 D:/RA-LSBO/x57-qualification-v1-final/physical-base。直接运行本目录 run.py 即会预检、正式执行并自动推送。可在 PowerShell 中运行

~~~powershell
& 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe' -B -u .\experiments\x57_case_b_formal\run.py --workers 12
~~~

- --prepare-only 只做环境、输入、五种方法前两次模拟提案及 Direct 零可行初始条件检查，无物理调用。预检日志为 check-*.log。外部解释器需要时用 --external-python 指定。
- 每条轨迹由独立进程按顺序选点，交给工作机的 RCAIDE 环境评价后再更新。并发上限为 12 个计算任务，每个任务仅允许一个 BLAS/OpenMP 线程。根据轨迹剩余数，并发可能低于上限。每个方法的优化器在物理评价时等待。
- D:/RA-LSBO/runs/x57-case-b-formal320-代码SHA前十位 存放 plan.json、progress.json、tasks/种子/算法/序号/ 下的证据和各臂的 optimizer.log、checkpoint_*.json。五算法都从相同 32 条 shared 记录开始。预计剩余时间按当前会话结算速率估算，初始化期间通常偏乐观。
- 原命令从固定目录恢复。已结算的轨迹不重算。未结束的轨迹从共享点回放提案，逐个比对设计和阶段，已计费的评价不再派发。发现已启动而未完成写回的任务会停止，保留工件供核查。勿同时启动两个相同批次。与资格任务共用 .x57-formal320.lock。
- 完成检查后自动发布到 results/x57-case-b-formal320-代码SHA前十位。上传失败可以原命令重试。--no-push 仅关闭发布。检查点保存于工作机，完成全批后统一上传。

## 比较协议

- 104729、130363、155921、196613、230003、262147 与 Case A Formal320 沿用相同种子编号。扩展设计空间后重新生成全部初始化点，不沿用 Case A 的设计或评价。每个种子 32 条共享初始化记录，两个推进布局各 16 个，沿用分层 LHS 与工程预筛。每种方法各 288 次在线评价。总计 6 × (32 + 5 × 288) = 8832 次物理调用。早停计费。无论初始化是否有可行解均保留。
- 保留原工程约束和主巡航段 47.5 nmi。载荷在 20.5 到 61.5 kg 之间连续变化。将 1156 kg 标定项分解为 1115 kg 固定质量与 41 kg 参考任务载荷。随设计载荷重新计算翼重、结构与飞行质量。基准重心处增减载荷。概念设计敏感性口径不代表真机适航包线。
- 五法最大化 m / E，其中 m 为 kg，E 为全任务储能消耗 kWh。固定运输距离只引入常数倍。性能代理直接学习负运输能效，optimization_loss = -1000 m / objective_Wh。物理目标 objective_Wh 仍保存实际储能消耗。端输出 47000 Wh 为独立约束。缺失的目标不插补。Direct 的失速异常隔离规则统一应用于全部方法。
- Direct 保留原结构化表示、阶段能量证据、构型共享、工程风险与 EI。32 次初始化后按原调度从第 33 次使用常数性能均值。LogCEI、SCBO 沿用 [Case A 混合变量候选池适配](../../ra_lsbo/experiments/comparison/methods.py)，每次使用 512 个通过预筛的候选，SCBO 是信赖域与可行性采样适配版。Mixed GA 沿用种群 32 的可行性优先实现，Random Search 使用条件空间均匀抽样及相同预筛。
- 主要结果为第 320 次的最佳可行运输能效，按种子配对，另存 32、48、64、96、128、192、256 次轨迹。无可行解时保留空值和未配对数。初始化已可行时各臂共用首解。保留首次可行评价次数、最优设计载荷和能耗、能量早停、失速违约及隔离次数。没有引入新的达标线。后续选取的阈值应作为探索性分析报告。

## 结果文件

report.json 汇总计费、实测峰值、检查点和配对统计。checkpoints.csv 保留每个种子和方法，paired.csv 按两种方法均有可行解的种子报告绝对和相对改善，trajectories.csv 复制共享前缀以便绘图。调用账本 calls_种子_方法.jsonl.gz 每次实际物理评价只存一次，shared 单独存档，含完整响应、阶段质量、约束和提案。SHA256SUMS.txt 校验归档文件。

X57_MOCK_FULL=1 时，test_formal.py 可在同时有 scikit-learn、BoTorch 和 PyTorch 的测试环境中执行缩小规模的模拟闭环。正式运行不读取模拟结果。
