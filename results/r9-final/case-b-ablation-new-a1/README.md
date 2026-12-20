# Case B 消融补充实验 · 新 A1

[返回最终实验结果](../README.md) · [工作机启动脚本](Start-CaseB-NewA1.ps1) · [固定代码版本](https://github.com/Luyi1235/RA-LSBO/commit/f9e1f21e738996c2fc6c2ec4821646863bdd713d)

**待归档。** 新 A1 的标识为 `complete_observations_only`。完整评价即使违反约束，仍保留可观测的目标和约束。未完成评价仅计入预算与去重，不更新能量模型、完成事件、校准、信赖域或表示学习。没有完整观测时，从通过预筛的设计中按种子采样。

## 工作机运行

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

| 检查点 | 每个种子新增评价 | 累计新增评价 |
|---|---:|---:|
| N16 | 8 | 48 |
| N32 | 24 | 144 |
| N48 | 40 | 240 |
| N64 | 56 | 336 |

工作机默认输出到 `D:\RA-LSBO\runs\x57-arch-b-new-a1-f9e1f21e73-r9`。N64 结束标记为 `VERIFIED_NEW_A1 64 336`。程序只保存本地结果，不自动提交。

## 汇总规则

新 A1 只从每个种子原有的 8 条共享记录开始学习，后续只接收自身评价结果。RA-LSBO、A2、A3 仅用于汇总，沿用[旧 A1 轮次](../case-b-ablation-old-a1/)中对应的三组记录。旧 A1 本身保留在原表，不混入新版四组统计。

- `calls.jsonl.gz` 只含新 A1 的新增评价。每个节点都包含此前历史。
- `paired.csv` 与 `raw_paired.csv` 比较完整算法和新 A1。
- `four_arm_checkpoints.csv`、`four_arm_paired.csv` 汇总新版四组运输效用。带 `raw_` 前缀的对应文件汇总原始能效。
- 归档时需保留 `plan.json`、`report.json`、`SHA256SUMS.txt` 和完整节点目录，核验原始归档来源、6 个种子和 336 次新增评价。
