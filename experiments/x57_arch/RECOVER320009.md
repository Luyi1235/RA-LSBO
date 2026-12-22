# R9 · Case A 种子 320009 独立补跑

原 40 路运行使用 `c02e4d334572993086aabdd6ad28b710a6896389`。保留其 checkout、所有回执、失败日志及运行目录。原任务可继续运行。本分支只使用 `recover320009.sh` 入口，不要在此启动整批实验。

## 定位和修复范围

五算法归档 `f6f582362ca0001181a720e7e46dc86a7a7c3f71` 中的 `caseA/caseA-server-003.jsonl.gz` 校验和为 `ed1fd381438d055b45a50b720683c5b514da4c9513aaf6c5b7ed814a94d5839f`。共享 N8 的第 3、4 次是完整评价，另外六次为工程提前终止。两个完整样本的 prop_fuselage_clearance 约束都是精确零。SMT 2.14.1 混合 KPLS 对这列的似然计算退化，梯度使用 33 维距离矩阵和一个 KPLS 参数时出现 reshape 错误。故障在建模阶段，不能触发候选拒绝计数。

每次拟合仍使用原 KPLS 和 CONT_RELAX。仅当传入某一约束模型的训练列逐项精确为零，才对这个独立子模型使用 SMT 自带的 NoOp，保留传入的初始超参数，跳过不可辨识的超参数优化。每次更新重新检查。若出现非零值则自动使用常规训练。目标模型、非零约束、选点与物理判定均沿用原定义。保留约束及全部原观测，不加扰动。NoOp 仍可能打印常量列及对数警告，检查预检结果和进程退出状态。该处理需要在实验方法中披露。

## 工作机下载，局域网部署

在工作机把本分支独立克隆到新目录，包含 .git，核对 HEAD 后用局域网传到服务器。无需服务器联网。使用服务器上原 40 路代码仓库的 Git 对象读取历史数据。设置 KPLS40_ARCHIVE_REPO 为那个含 f6f5823 的本地 Git 仓库绝对路径。新仓库也含该提交时可省略此变量。沿用原来的 R9_PYTHON、R9_EXTERNAL、X57_R9_PHYSICAL、KPLS40_RUNS 等路径。KPLS40_RUNS 指向包含原批次目录的 runs 父目录。

在服务器新仓库根目录执行。以下示例按原先的目录结构设置，若旧 checkout 名不同则换成现场路径。

```bash
export KPLS40_ARCHIVE_REPO=/mnt/sda/work/ra-lsbo-archsbo-kpls40/checkout-c02e4d3345
bash experiments/x57_arch/recover320009.sh --check
```

检查输出应含 N8 PASSED、valid=2、dim=1 和唯一的全零列 prop_fuselage_clearance。正式启动还会核验原批次的 isolated.json、对应的 probe.log、affinity.json 和原任务目录。只有原批次已隔离本种子且没有 N9 及以后任务证据时才允许补跑。若不符合，保留日志核查，勿手工修改运行状态。

```bash
nohup bash experiments/x57_arch/recover320009.sh --run --until 64 >>recover320009.log 2>&1 </dev/null &
```

仅复用原来的 A/320009 逻辑处理器，共享 N8 不重算。补跑 N9 至 N64 共 56 次物理评价，仍保留每个位置连续拒绝 100 次转一次付费随机评价的规则。独立补跑目录为 `x57-r9-archsbo-kpls40-c02e4d3345-recover-A320009`。如需续跑，保留相同路径和提交，重用上述入口。不得并行重启原 40 路作业。原批次最终可能报告 incomplete，因为其台账有意保留原隔离记录。

## 汇总

待原 Case A 其余 19 条和补跑 1 条都到 N64 后执行以下命令。可在所有 20 条都达到较早节点后先用 --until 16、32 或 48。

```bash
bash experiments/x57_arch/recover320009.sh --merge --until 64
```

汇总不产生物理调用。程序按各自的原始计划和目录验证回执，缺失时拒绝发布。结果在独立补跑目录的 merged-caseA/all20-n64 等目录。保留两个代码 SHA、每次触发的 zero_constraints、随机兜底和真实预算记录。Case B 沿用主批次。不要把主批次的 19 条和合并后的 20 条再次相加。

离线测试可用 `python -B -m unittest experiments.x57_arch.test_recover320009 experiments.x57_arch.test_kpls40 experiments.x57_arch.test_external20`。
