# Case B 补充实验 · 新 A1 · N64

[返回最终实验结果](../README.md) · [工作机启动脚本](Start-CaseB-NewA1.ps1) · [固定代码版本](https://github.com/Luyi1235/RA-LSBO/commit/f9e1f21e738996c2fc6c2ec4821646863bdd713d)

**已归档，仅作补充。** Case B 的[正式消融](../case-b-ablation-old-a1/README.md)继续使用旧 A1。本页结果暂不纳入正式消融统计、排名或结论。

## 新 A1 的定义

新 A1 的标识为 `complete_observations_only`。完整评价即使违反约束，仍保留可观测的目标和约束。未完成评价仅计入预算与去重，不更新能量模型、完成事件、校准、信赖域或表示学习。没有完整观测时，从通过预筛的设计中按种子采样。

## 归档与复核

[完整归档](archive/) · [工作机原提交](https://github.com/Luyi1235/RA-LSBO/tree/37e06393dee7cd4de2fb0d992a257ef96c1626be) · [运行清单](archive/publication.json) · [SHA-256 校验清单](archive/SHA256SUMS.txt) · [启动日志](archive/launcher/) · [六个种子的原始回执和求解器工件](archive/worker-artifacts/)

本目录按原提交保留全部 130 个文件。工作机复用 [Case B 原始轮次](https://github.com/Luyi1235/RA-LSBO/commit/c31d3a92a5a05eb17d9d0b867479650a9b2fae97) 的 48 条共享初始评价。调度能量上限为 47,000 Wh，峰值并发为 6，无隔离轨迹。新增 336 次评价均已结算，其中 226 次可行、39 次完整但违反约束、71 次能量早停。归档过程未新增评价。

启动器没有记录 Python 退出码。标准输出包含 `VERIFIED_NEW_A1 64 336`。四个检查点的台账校验值与清单一致，早期台账与 N64 对应记录逐条一致。

## N64 补充结果

运输效用越高越好。六个种子中，完整算法与新 A1 各胜三次。下表的可行数和早停数仅统计每个种子第 9 至 64 次自主评价。

| 种子 | RA-LSBO 效用 | 新 A1 效用 | RA-LSBO 可行数 | 新 A1 可行数 | RA-LSBO 早停数 | 新 A1 早停数 |
|---|---:|---:|---:|---:|---:|---:|
| 104729 | 1.79028 | 1.82491 | 50 | 45 | 1 | 0 |
| 130363 | 1.84772 | 1.87123 | 46 | 50 | 3 | 1 |
| 155921 | 1.85391 | 1.87502 | 50 | 43 | 0 | 2 |
| 196613 | 1.82008 | 1.81348 | 45 | 27 | 4 | 22 |
| 230003 | 1.85816 | 1.83795 | 47 | 53 | 0 | 0 |
| 262147 | 1.79325 | 1.76132 | 50 | 8 | 4 | 46 |
| 效用均值与次数合计 | 1.82723 | 1.83065 | 288 | 226 | 12 | 71 |

运输效用的样本标准差分别为 0.03053 和 0.04196。新 A1 的 71 次能量早停中，有 68 次集中在种子 196613 和 262147。后者第 37 至 64 次评价连续早停，训练数据维持在 18 条。样本仅有 6 对，需结合逐种子差异解读。

[逐次轨迹](archive/results/N64/trajectories.csv) · [自主选点记录](archive/results/N64/search.csv) · [原始能效对比](archive/results/N64/raw_paired.csv) · [评价台账](archive/results/N64/calls.jsonl.gz) · [运行计划](archive/results/N64/plan.json) · [结果报告](archive/results/N64/report.json)

## 四个检查点

相对变化为每个种子上完整算法相对新 A1 的运输效用变化率的算术平均。胜负按完整算法视角统计。各节点的新增评价数为累计值。

| 节点 | 累计新增评价 | RA-LSBO 均值 | 新 A1 均值 | 相对变化 | 胜 / 负 |
|---|---:|---:|---:|---:|---:|
| [N16](archive/results/N16/) | 48 | 1.74182 | 1.74821 | −0.233% | 4 / 2 |
| [N32](archive/results/N32/) | 144 | 1.80398 | 1.80818 | −0.206% | 2 / 4 |
| [N48](archive/results/N48/) | 240 | 1.82053 | 1.82014 | +0.036% | 3 / 3 |
| [N64](archive/results/N64/) | 336 | 1.82723 | 1.83065 | −0.167% | 3 / 3 |

## 工作机运行记录

以下命令仅供复现，查看归档无需启动实验。

在已有的 Luyi1235/RA-LSBO 克隆目录中打开 PowerShell，用下面的命令启动。使用独立工作树，首次执行会从 origin 拉取固定代码和参考归档。默认使用现有的 Rcaide_vsp 环境和工作机 physical-base。若安装位置不同，请相应调整路径。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $sha = 'f9e1f21e738996c2fc6c2ec4821646863bdd713d'
    $py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
    $work = 'D:\RA-LSBO\case-b-new-a1-' + $sha.Substring(0,10)
    if (!(Test-Path -LiteralPath $py)) { throw "Missing Rcaide_vsp interpreter $py" }
    if (!(Test-Path -LiteralPath $work)) {
        git fetch --no-tags origin refs/heads/dev/r9-case-b-new-a1-w6
        if ($LASTEXITCODE) { throw 'Fetch failed' }
        $tip = git rev-parse FETCH_HEAD
        if ($LASTEXITCODE -or $tip -ne $sha) { throw 'Unexpected supplement version' }
        git -c core.autocrlf=false worktree add --detach $work $sha
        if ($LASTEXITCODE) { throw 'Cannot create the isolated worktree' }
    }
    $head = git -C $work rev-parse HEAD
    if ($LASTEXITCODE -or $head -ne $sha) { throw 'Wrong worktree version' }
    Push-Location -LiteralPath $work
    try {
        & $py -B -u experiments\x57_arch\case_b_new_a1.py --run --until 64
        if ($LASTEXITCODE) { throw 'Inspect new A1 logs and receipts before resuming' }
    } finally {
        Pop-Location
    }
}
```

固定 6 路并发，每个种子一条独立轨迹，数值库单线程。程序先校验环境、原归档和冷启动、热启动提案，再执行物理评价。将 `--run` 改成 `--check` 可只做预检。中断后用原命令恢复。若存在已启动但缺少可信回执的任务，先检查日志和台账，避免重复派发。

工作机默认输出到 `D:\RA-LSBO\runs\x57-arch-b-new-a1-f9e1f21e73-r9`。N64 结束标记为 `VERIFIED_NEW_A1 64 336`。程序只保存本地结果，不自动提交。

## 汇总规则

新 A1 只从每个种子原有的 8 条共享记录开始学习，后续只接收自身评价结果。RA-LSBO、A2、A3 仅用于汇总，沿用[旧 A1 轮次](../case-b-ablation-old-a1/)中对应的三组记录。旧 A1 保留在正式消融表中。归档中的四组对比表仅用于本次补充分析。

- `calls.jsonl.gz` 只含新 A1 的新增评价。每个节点都包含此前历史。
- `paired.csv` 与 `raw_paired.csv` 比较完整算法和新 A1。
- `four_arm_checkpoints.csv`、`four_arm_paired.csv` 汇总补充实验的四组运输效用。带 `raw_` 前缀的对应文件汇总原始能效。
- [四组检查点统计](archive/results/N64/four_arm_checkpoints.csv)与[四组配对结果](archive/results/N64/four_arm_paired.csv)均保留工作机原始文件。
