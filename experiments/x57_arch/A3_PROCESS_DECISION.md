# R9 新 A3 正式消融 · 40 个独立物理核心

[运行入口](start_a3_process20.sh) · [调度与核验](a3_process20.py) · [消融实现](r4_policy.py) · [决策权重](process_gate.py)

本分支以 `4dbe9953a6984f09a44e32f82ede4f0ec46dc6f1` 为基础。正式 A3 使用 `no_process_risk_decision`。旧 `no_risk_head` 只用于复现原实验。运行新 A3 请使用以下入口，旧 ablation14 脚本保持原义。不要改旧结果标签。

## 工作机下载，局域网部署

1. 从 Luyi1235/RA-LSBO 的 `dev/r9-a3-process20-w40` 获取交付的固定提交。独立检出并核验 HEAD，连同 .git 一起传到服务器新目录。保留 Linux 换行，已有作业和旧目录保持不变。服务器无需联网。
2. 复用 R9 消融的物理 Python、RCAIDE_LEADS 1.2.1 和冻结资产。A3_ARCHIVE_REPO 指向本地含 `f6f582362ca0001181a720e7e46dc86a7a7c3f71` 的 Git 仓库。若没有，由工作机另行获取分支 `results/r9-external20-five-n64-9b79a77e51` 并将 .git 随仓库传入。入口通过 git cat-file 查固定提交，校验原始分片、计划、初始化和对照回执。
3. 根据服务器当时的 lscpu -e=CPU,SOCKET,CORE,ONLINE、允许的 CPU 集、现有任务绑定及负载，选 40 个空闲物理核心。A3_CPUS 填 40 个 Linux 逻辑 CPU 编号，前 20 个对应 A，后 20 个对应 B。可写逗号列表或连续范围。每个物理核心仅选一个线程。建议每案均匀分配到各插槽。A3_EXCLUDE_CPUS 可列出已有任务保留的 CPU，入口同时排除同核超线程。程序检查物理核唯一性，不会替其他用户预留资源。
4. 在服务器新检出仓库根目录执行以下命令。路径与原 84 路脚本兼容，可按实际部署覆盖。先将 A3_EXPECT_SHA 设置为交付的完整代码 SHA，A3_CPUS 设置为本次选定的 CPU 列表，保持输出目录唯一。

```bash
set -euo pipefail
: "${A3_EXPECT_SHA:?set the delivered full commit SHA}" "${A3_CPUS:?set 40 CPU IDs}"
export A3_EXPECT_SHA A3_CPUS
test "$(git rev-parse HEAD)" = "$A3_EXPECT_SHA"
export R9_WORK=${R9_WORK:-/mnt/sda/work}
export R9_PYTHON=${R9_PYTHON:-"$R9_WORK/ra-lsbo-r9-server/envs/physical/bin/python"}
export X57_R9_PHYSICAL=${X57_R9_PHYSICAL:-"$R9_WORK/ra-lsbo-r9-server/assets-8adc68bb/physical-base"}
export A3_ARCHIVE_REPO=${A3_ARCHIVE_REPO:-"$R9_WORK/ra-lsbo-archsbo-kpls40/checkout"}
export A3_RUNS=${A3_RUNS:-"$R9_WORK/ra-lsbo-a3-process20/runs"}
git -C "$A3_ARCHIVE_REPO" cat-file -e 'f6f582362ca0001181a720e7e46dc86a7a7c3f71^{commit}'
mkdir -p "$A3_RUNS"
entry=experiments/x57_arch/start_a3_process20.sh
bash "$entry" --plan
bash "$entry" --check
nohup bash "$entry" --run --until 64 >>"$A3_RUNS/a3-process20.log" 2>&1 </dev/null &
echo "$!"
```

## 核验与恢复

- 预检在 40 个独立策略进程中各做一次 N9 选点，不调用物理求解器。首次 --run 若缺少预检会自动执行。计划、依赖、代码 SHA、绑核和预检候选 ID 持久化。正式执行重新计算 N9 并核验一致。首次正式派发应看到 DISPATCH 40 与两案各 20 条 TRAJECTORY。单轨迹在选点与求解间交替，活动物理进程数可能低于 40。
- 每案 20 个种子，共 320 条共享 N8 回执，仅新 A3 的 N9–N64 可以调用物理求解器。N16、N32、N48、N64 两案累计新增评价位为 320、960、1600、2240。外部五算法不重跑。RA-LSBO 后续历史用于报告，不进入选点进程。
- 物理子进程的外层等待上限为 3600 秒，记录在 solver_wall_seconds。原归档 config.runtime.timeout_seconds 的 1800 保留用于身份对照。物理请求、模型阈值和优化器超参数不变。该上限不包含选点时间。study 为原协议元数据，本次的实际干预见 active_ablation、arms 及 A3 审计记录。
- 根目录为 A3_RUNS/x57-r9-a3-process20-w40。查看 affinity.json、caseA 和 caseB 的 progress.json、单轨迹日志、tasks 和出现异常时的 isolated.json。协调器锁防止同一目录并行启动。正式运行时单条异常隔离，其余继续。恢复使用相同提交、环境、目录与绑核重启同一 --run 命令。跳过已完成轨迹，未完成轨迹按顺序重放选点并核验回执。遇到已有 started.json 且没有完整结果的槽位须检查原日志，禁止删除执行声明、代填或自动重算。
- 各案独立写入 all20-n16、all20-n32、all20-n48、all20-n64，含新增回执、配对表、轨迹、报告和 SHA256SUMS.txt。paired_old/new 分别为前 6 和后 14，主表为全部 20。Case B 另列 raw 表。可用 --summarize --until 64 只读核对回执并重建导出。没有自动上传步骤。

## 研究问题

在共享性能代理、常规工程约束和评价预算的条件下，把部分观测与跨构型共享得到的过程风险预测用于候选选择，能否让相同预算获得更多可用设计和更好的最优可行解？

A1 检查反馈来源，A2 检查共享范围，A3 检查整个过程风险分支对决策的总贡献。三者有嵌套关系。A3 不证明双模型优于任意单模型，也不证明独立完成头、概率融合或某种核函数单独有效。

## 固定的干预

- 沿用 R9 的表示、性能代理、阶段切换、候选池生成规则、局部搜索配额、预筛、常规约束代理及其边界项。实际候选和历史可能随决策自然分化。
- 完成头、过程约束模型、部分观测、跨构型核与在线校准照常更新。对每个候选，将过程约束项与完成修正项的决策对数权重均置为零。相应边界项也为零。冷启动排序、分支选择、局部搜索、最终比较及恢复候选均使用此规则。预测不能作为隐藏筛选或同分裁决依据。
- A3 放弃过程约束的全部预测性权重，包括从完整记录中得到的部分。47,000 Wh 过程上限、真实超限中止、可用性判定、历史可行解更新和计费均照旧。这项设计不单独识别融合公式或非线性边界项的效果。
- `risk_audit` 的各阶段 effects 记录实际评分项。`applied_process_weight` 始终为 1。`shadow_process_forecast` 记录模型的原始预测，prediction 中的 reach_factor 用于还原预测，并非施加的权重。不要把用于计算的中性乘子 1 当作成功概率。模型保留训练开销，不能据此比较删去模型能节省多少时间。

## 复核方法

1. 在项目原始依赖环境运行 `python -m unittest experiments.x57_arch.test_process_gate experiments.x57_arch.test_r9 experiments.x57_arch.test_a3_process20`，不允许跳过张量测试。通过原 R9 策略进程对两案执行冷、热合成预检，使用新标识；回归验证完整方法和旧 A3。
2. 冻结同一历史和候选池，改变过程概率，验证 A3 的全候选分数、连续梯度、分支顺序、同分处理和最终设计不变。改变一般工程裕度时排序仍应有响应。使用端到端完整方法作为阳性对照。检查同一固定池下温启动 A3 与完整方法去掉 usable_energy、completion、resource_bonus 后的打分相符。
3. 用 Case A 的 130363、380041 在共享前 8 次全部中止的历史下验证零梯度、去重、同分及后续预算推进。阶段切换要求至少已有一个可用设计且已有至少 3 个有效目标值。不能用缺失目标伪造性能记录。
4. 冻结独立清单和输出目录。两案各复用 20 个共享 N8 初始集合，每种子续算 N9 至 N64。预算为 40 条轨迹、2240 个在线评价位。记录环境版本、代码、校验和、异常及恢复过程。禁止跨策略续写旧 A3，禁止沿旧轨迹离线换分冒充新实验。
5. 以两案各 20 个配对种子为主，报告 N64 最优可行目标与成功获得可行解的比例。另报 N16/32/48、在线可用率、工程提前中止率、首次可行评价序号。未获可行解需记录未命中，不填造目标。前 6、后 14 仅作分组描述。披露新定义形成于旧结果之后，不以胜负选择最终版本。
