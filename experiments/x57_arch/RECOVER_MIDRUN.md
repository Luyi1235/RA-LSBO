# R9 ArchSBO Case A 中途隔离恢复

仅适用原批次 c02e4d334572993086aabdd6ad28b710a6896389。计算延续 731dd488a1d6ef19776bfc945244d82c1ab6257d 中的全零约束保护。原批次、320009 独立补跑和 Case B 可继续运行，勿同时重启原批次或另开同种子任务。

|种子|两条完整评价|原始历史沿用至|新增区间|新增调用预算|
|---|---|---|---|---|
|130363|N9、N24|N24|N25–64|40|
|380041|N14、N16|N16|N17–64|48|

两条轨迹 N8 完整样本数都是 0。第二条完整记录到达后，prop_fuselage_clearance 训练列全为精确零，首次拟合时 SMT 2.14.1 在似然梯度中试图把一个参数重排成 33 列。仅对全零约束列使用 SMT NoOp 跳过超参数优化，每次拟合重新检查，出现非零值即恢复默认训练。约束仍参与预测及判定。模型异常不占物理预算，也不计入候选拒绝。保留每步 100 次原生拒绝后随机选一个合格点并正常计费的规则。论文中应披露数值保护及启用位置。

## 部署

工作机独立克隆本开发分支，核对固定 SHA，连同 .git 通过局域网复制到服务器独立目录。保留旧仓库、运行目录和两个 Python 环境。下列命令在新仓库根目录执行。KPLS40_ARCHIVE_REPO 指向含 f6f582362ca0001181a720e7e46dc86a7a7c3f71 的原仓库。KPLS40_RUNS 指向原批次父目录。若现场曾覆盖 R9_PYTHON、R9_EXTERNAL、X57_R9_PHYSICAL，保持原值。

```bash
export KPLS40_ARCHIVE_REPO=/mnt/sda/work/ra-lsbo-archsbo-kpls40/checkout
export KPLS40_RUNS=/mnt/sda/work/ra-lsbo-archsbo-kpls40/runs
nohup bash experiments/x57_arch/recover_midrun.sh --run --until 64 >>recover-midrun.log 2>&1 </dev/null &
echo "$!"
```

仅两个 worker，每个沿用原 affinity.json 中自己的一个 CPU。输出在原批次名后加 -recover-midrun-A 的同级目录下。每个 worker 独立进行零物理调用核验，读取固定历史 N8，验证原始回执，逐次重放原始选点、拒绝明细和反馈。仅容许旧提案缺少新增的空列表 zero_constraints。到达首个新位置，检查训练样本数、保护列、提案记录并固定首个新提案，打印 REPLAY PASSED 后才可发给物理求解器。任何分歧隔离对应轨迹。原始前缀只读。新进度只统计新增 88 次，重启同一命令时仍复验已有回执。

如仅需预检，单独使用 bash experiments/x57_arch/recover_midrun.sh --check。它运行到各自第一个可提交候选即停，物理调用为零，成功时输出 CHECK PASSED。正式 --run 内置相同核验，直接运行可省去重复选点。勿并发运行两种模式。出现 GATE 表示候选已生成但未通过工程检查，留意每条日志中的 NATIVE_SECONDS、ZERO_CONSTRAINT_NOOP 和 ASK_SECONDS。若再次隔离，保留日志和目录，勿清理任务证据或强行填补行。

## 结果合并

原批次其余 17 条、旧补跑 320009 和本次两条到达目标后，在同一环境执行下列命令。原单种子合并入口不能处理分段历史。

```bash
bash experiments/x57_arch/recover_midrun.sh --merge --until 64
```

按种子和评价序号选择原目录与对应的 plan，逐条验证并在新目录下的 merged-caseA 中导出 N16/N32/N48/N64。每个检查点覆盖 20 个种子与 6 个算法。N64 的 ArchSBO 在线评价数合计 1120，含本次 88 次。不会改写旧结果或自动上传。
