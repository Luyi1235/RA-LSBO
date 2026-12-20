# R9 两个算例的服务器实验

本入口从工作机 R9 版本 `8900f7b4ee3c0dff81d46bdee262d1901bfed329` 派生。使用独立检出目录，保留原工作机消融目录、原 A1 和原启动脚本。新入口不上传结果。

## 实验矩阵

使用 6 个配对种子 104729、130363、155921、196613、230003、262147。每条轨迹从共享的 8 个初始点开始，顺序评价到 N64，按 N16、N32、N48、N64 汇总。

| 实验 | 新轨迹 | 新评价 |
| --- | ---: | ---: |
| Case 1 消融，含完整 RA-LSBO 和 48 次共享初始化 | 24 | 1,392 |
| Case 1 外部对比，复用同一批初始点和完整算法 | 24 | 1,344 |
| Case 2 外部对比，复用原 R9 初始点和完整算法 | 24 | 1,344 |
| 总计 | 72 | 4,080 |

另有 12 次 Case 1 资格检查，三种布局均须取得有效完整反馈。首次全部运行共 4,092 次新评价。资格检查和共享初始化分别最多并发 12 和 48 个任务。在线阶段共用一个最多 72 路的任务池，每个优化器和求解器的数值库限单线程。并发上限不设置 CPU 亲和性，实际占用受可用逻辑处理器、内存、求解时间和检查点同步影响。应给常驻优化器和并发物理子进程同时留出内存。

- Case 1 即 A，固定载荷 41 kg，最小化任务储能消耗 Wh。A1 使用 `complete_observations_only`。完整但不可行的评价保留真实目标和约束。未完成评价只记账和去重，不更新表示、信赖域、恢复搜索、能量、到达事件或校准。若没有完整评价，按种子和预算位置从通过预筛的设计中采样。A2 为 `local_risk`，A3 为 `no_risk_head`。
- Case 2 即 B，沿用工作机 R9 物理模型和运输效用最大化目标，同时导出原始 kg/kWh。两个算例调度上限均为 47,000 Wh。截断时不填造最终目标。
- 四个对照为在线 logCEI、适配版 SCBO、混合变量遗传算法和随机搜索，标识分别为 `logcei_screened_online`、`scbo_screened_online`、`mixed_variable_ga`、`random_search`。每个算例内共用设计空间、筛选和评价口径。

## 本地执行

在新分支的干净仓库根目录运行。使用工作机已验证的 Rcaide_vsp 环境和 Formal320 physical-base，RCAIDE_LEADS 版本 1.2.1。外部 GP 方法使用工作机的 x57-baseline-py311 或等价环境。无执行标志时只打印计划。

```powershell
$py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
$entry = 'experiments\x57_arch\server_r9.py'
& $py -B -u $entry
& $py -B -u $entry --check
if ($LASTEXITCODE -ne 0) { throw 'R9 preflight failed' }
& $py -B -u $entry --run --study all --workers 72 --until 64
```

`--check` 校验输入并以合成反馈测试各算法的冷、热启动，不执行物理评价。`--run` 会先执行同样的检查。可用 `--study case1` 仅运行 Case 1 两组实验，或 `--study case2` 仅运行 Case 2 外部对比。两个选项对应 48 和 24 条轨迹。若需先检查 N16，可用 `--until 16`，随后用同样参数改到 64。保持代码、解释器、路径和并发数一致。

跨机运行时用 `--physical`、`--runs`、`--reference`、`--external-python` 分别指定物理目录、输出根目录、Case 2 参考归档父目录和外部 GP 解释器。Windows 默认参考目录是 `D:\RA-LSBO\runs\x57-arch-b-ablation-8900f7b4ee-r9`。其他系统应显式设置路径，提前验证求解器和物理文件清单。

## 归档与补汇总

Case 2 必须有 `x57-arch-b-ablation-8900f7b4ee-r9-n8` 目录。每个节点目录需保留 `plan.json`、`report.json`、`calls.jsonl.gz` 和 `SHA256SUMS.txt` 原始字节。可原样复制已有目录，或从对应的 `results/<节点目录名>` 分支取回。以下示例在独立目录解包一个节点，修改 n8 为 n16、n32、n48、n64 可获取后续节点。

```powershell
$name = 'x57-arch-b-ablation-8900f7b4ee-r9-n8'
$dest = 'D:\RA-LSBO\r9-reference'
New-Item -ItemType Directory -Force -Path $dest | Out-Null
git fetch --no-tags origin "refs/heads/results/$name"
if ($LASTEXITCODE -ne 0) { throw 'Missing result branch' }
git archive --format=tar -o "$dest\$name.tar" FETCH_HEAD "results/$name"
if ($LASTEXITCODE -ne 0) { throw 'Archive failed' }
tar -xf "$dest\$name.tar" -C $dest
if ($LASTEXITCODE -ne 0) { throw 'Extraction failed' }
& $py -B -u $entry --check --reference "$dest\results"
```

使用上述解包路径时，正式运行和补汇总也要加 `--reference "$dest\results"`。只向优化器传入 N8 共享记录。若对应工作机节点尚未发布，先保留外部算法台账和 `external-only-n<N>.csv`。补齐参考归档后用 `--summarize --study case2 --until 64` 重新汇总已完成的节点，不调用物理求解器。若只完成 N16，指定 `--until 16`。

输出位于 `<runs>/x57-r9-comparison-<提交前10位>/`。各算例在 caseA、caseB 下保存逐点评价和累计节点结果。使用 `external_paired.csv`、`ablation_paired.csv` 查看按种子配对的统计，对应的 `*_checkpoints.csv` 和 `*_trajectories.csv` 用于绘图。Case 2 的 `raw_paired.csv` 和 `raw_checkpoints.csv` 使用原始能效。无可行解时最优值留空，配对表另列单侧成功数。各节点包含此前历史，不应跨节点累加。

遇到中断可使用相同命令恢复。程序会核验已有请求、响应和选点，已启动但缺少可信回执的任务不会自动重投。若出现 `isolated.json`，检查对应的任务日志和回执，保留原台账。仅将完整配对的报告用于结论。
