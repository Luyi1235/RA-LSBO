# 解析算例 v0.4 论文结果冻结记录

2026-12-26 · [返回结果总页](../README.md) · [固定数据快照](https://github.com/Luyi1235/RA-LSBO/tree/9927e2b9735d388c04422f8016e3943510526502/results/r9-final)

论文使用 [`9927e2b9735d388c04422f8016e3943510526502`](https://github.com/Luyi1235/RA-LSBO/commit/9927e2b9735d388c04422f8016e3943510526502) 的解析算例结果。该提交同时包含 X-57 表，冻结范围仅限解析算例。以下数据链接均指向该提交。

## 冻结快照取数

[当前正文六方法](../external6/README.md)沿用冻结值。以下行数和固定链接均对应分表前的快照。当前分支复核时将正文表与[独立存档](../additional/)按冻结顺序拼回，核验同一批数据。

| 文件 | 选择 `case=v0.4` 后 | 用途 |
|---|---:|---|
| [paper_n64.csv](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/tables/paper_n64.csv) | 12 行 | N64 最优可行任务时间、成功数、配对胜负 |
| [paper_summary.csv](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/tables/paper_summary.csv) | 48 行 | N16、N32、N48、N64 统计 |
| [paper_per_seed.csv](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/tables/paper_per_seed.csv) | 960 行 | 逐种子分析与绘图 |

外部对比取 `study=common` 和 `external`，消融取 `common` 和 `ablation`。两组共用同一批原版 RA-LSBO。Sobol 的 `study=passive`，单列为被动采样参照。完整逐轮数据见[原版 RA-LSBO、A1、A2、A3 与 Sobol 日志](https://github.com/Luyi1235/RA-LSBO/tree/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/analytical-v04/logs)和[七个外部算法的评价回执](https://github.com/Luyi1235/RA-LSBO/tree/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/sources/analytical-external/evidence)。

## 版本和预算

- 固定种子 530001–530020，每条轨迹含 8 个共享初始点和 56 次在线评价。提前中止计入预算。去除外部与消融间重复引用的 RA-LSBO 后，共 240 条 N64 轨迹，含 20 条 Sobol 参照。
- 保留[原版解析候选搜索](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/analytical-v04/trial.py)。A1 只从完整评价学习，A2 限制风险信息在同一完整离散构型内共享，A3 保留风险预测并取消其对选点分值的影响。后续搜索策略探索和追加诊断均在冻结范围之外。
- 外部对比保留 ArchSBO、CBOB、BE-CBO、logCEI、SCBO adapted v3（`scbo_local_v3`）、原版 GA（`mixed_variable_ga`）和 Random Search。SCBO 在观察初版结果后修订，整组采用 v3 的 20 个种子。[适配及随机兜底记录](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/analytical20/README.md) · [代码与数据版本](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/sources/versions.json)
- N64 时 SCBO 的 530007、GA 的 530007 和 530015 未获可行解，保留原记录，目标值留空。在线可行率按每组全部 1,120 次在线评价计算。

## 统计和核验

每个种子取预算内的最短可行任务时间，单位为分钟。论文主表列成功种子的均值 ± 样本标准差及成功数。配对胜负仅统计双方均成功的种子。[原消融方案](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/analytical-v04/protocol04.md)中的中位数和配对胜负继续保留。均值与标准差是后续统一的展示口径。

复核值为 RA-LSBO **47.1723 ± 0.7538 min** 和 A2 **47.3118 ± 0.9225 min**。RA-LSBO 平均缩短 8.37 秒，12 胜 8 负，双侧精确符号检验原始 p 值为 0.503。RA-LSBO 对 ArchSBO 为 11 胜 9 负。

冻结时已核验 7,840 条外部在线评价回执、原始消融与参照日志、四个预算的逐种子目标和在线可行数。统计表复算通过原校验清单。[复算方法](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/tables/README.md) · [模型与消融校验清单](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/analytical-v04/SHA256SUMS) · [外部数据校验清单](https://github.com/Luyi1235/RA-LSBO/blob/9927e2b9735d388c04422f8016e3943510526502/results/r9-final/sources/analytical-external/SHA256SUMS.txt)

在仓库的 `results/r9-final` 目录运行以下命令，可单独核验三张表中的解析行。校验包含原表头，保留行序和换行符，允许 X-57 数据行独立更新。

```bash
python - <<'PY'
from hashlib import sha256
from pathlib import Path

expected = {
    "paper_n64": (12, "276c3708a1058ab50fc1565b034e981fa568053201bf88ca3e8c91fe90b52e05"),
    "paper_summary": (48, "c4f39bc3744af80cb9d2a313f555bafaa3898ff79528bcfa73e19a977c0a755a"),
    "paper_per_seed": (960, "981810294f3b927800c163693f86f09be0bcc9781eac183a22602c2f117d97a7"),
}
for name, target in expected.items():
    lines = Path(f"tables/{name}.csv").read_bytes().splitlines(keepends=True)
    rows = [line for line in lines[1:] if line.startswith(b"v0.4,")]
    extra = name.removeprefix("paper_")
    for d in ("SCBO", "BE-CBO"):
        more = Path(f"additional/{d}/{extra}.csv")
        if more.exists():
            content = more.read_bytes().splitlines(keepends=True)
            assert content[0] == lines[0]
            rows.extend(line for line in content[1:] if line.startswith(b"v0.4,"))
    order = ["RA-LSBO","ArchSBO","CBOB","BE-CBO","logCEI","SCBO adapted",
             "GA","Random Search","A1","A2","A3","Sobol"]
    def sort_key(line):
        data = dict(zip(lines[0].decode().strip().split(","),line.decode().strip().split(",")))
        if name=="paper_per_seed":
            return int(data["budget"]), data["method"], int(data["seed"])
        return int(data["budget"]), order.index(data["method"])
    rows.sort(key=sort_key)
    actual = len(rows), sha256(lines[0] + b"".join(rows)).hexdigest()
    if actual != target:
        raise SystemExit(f"Mismatch in {name}: {actual}")
    print(name, "OK", len(rows))
PY
```
