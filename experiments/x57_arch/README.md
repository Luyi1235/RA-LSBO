# Case B 消融实验

使用已有的四组消融和六个开发种子。完整方法统一记作 RA-LSBO。
工作机从同一提交启动一次，连续计算到 64，分四次上传，节点之间不等待人工确认。
本轮无需运行 P0.15 翼面积扫描、Case A 或外部对比。

| 方法 | 运行标识 | 与完整方法的差异 |
| --- | --- | --- |
| RA-LSBO | RA-LSBO | 完整方法，沿用原信息共享和风险学习 |
| A1 | no_partial_energy | 能量模型仅用完整任务，仍使用完成标签 |
| A2 | local_risk | 按构型分支隔离完成、能量及五个工程裕度模型，保留性能共享 |
| A3 | no_risk_head | 关闭完成概率权重，使用完整任务终端能量裕度，保留原生工程约束 |

复用 x57_case_b_formal、x57_case_b_ablation 和 x57_case_b_sharing 的策略实现。
每个种子的 8 个初始化点由四组共享，三类布局按 3/3/2 轮换。
每个方法每个种子追加 56 次序贯评价，目标为最大化满足约束的 kg/kWh。
资格检查复用 8 条已校验的 P0 对照，并重新核算 003、006、009、012 的主辅低速反馈。
资格数据不进入训练。每类布局至少有一次完整、未隔离的观测才进入优化。

| 轨迹长度 | 累计优化评价 | 含 4 次资格复核的评价上限 |
| ---: | ---: | ---: |
| 16 | 240 | 244 |
| 32 | 624 | 628 |
| 48 | 1008 | 1012 |
| 64 | 1392 | 1396 |

沿用当前构型变量及范围。独立翼尖、独立前缘、主辅中的主桨和辅助桨短舱湿面积系数依次为
1.0、0.8、0.8、0.8。主辅构型沿用已验证的总设计推力 630 N、辅助电机定容及折叠阻力模型。
保留参考电机的功率和扭矩上限，超出定容范围的候选在派发前筛除，48 个原始初始化点全部通过。
主辅正式低速筛选采用 Current，独立翼尖和独立前缘保留 Common。所有方法均采用
8°、48×5 网格、31.4 m/s，正式任务的储能、其他约束、提前终止和信息共享规则不变。
主辅依据 DER 段辅助电机电流与设计电流的比值分配转速。低速端功率不超过同机型
Common 的已选功率，检查最低任务 SOC 下的电气状态、主辅电流比以及辅助电机
设计点、任务段、低速点的轴功率和扭矩。通过检查后一律采用 Current，即使结果更差。
求解没有可用分配时只允许电气和载荷检查通过的 Common 回退。无吹流工况保留干机翼估算。
诊断报错或驱动超限的低速标签隔离，回执校验冲突则停止。此模型仍为工程近似。

## 从 2211524289 版切换

先在旧版专用控制台按一次 Ctrl+C，等待旧协调器和相关子进程退出。保留原目录及所有回执。
换用新提交和新工作树。禁止复制旧优化器状态、选点序列或可行性标签。每条轨迹重新
从共享 8 点开始。历史物理任务只在阶段、种子、方法、序号、完整设计和物理配置匹配，
且请求、质量和响应校验通过时按原始数据重算。未完成的旧任务不计入新版轨迹。
此前完成但新轨迹未选中的点不进入训练，也不计入新版预算。旧目录在新版续跑时仍要保留。

report.json 中 evaluations 为本阶段累计评价数，等于新物理调用 new_calls 与复用
replayed_calls 之和。资格阶段的 8 条 P0 对照另列 reused_calls。low_speed.csv 记录
正式反馈、原始裕度和回退或隔离原因。原始 response.json 和 settled.json 保持不变，
row.json 与归档采用正式反馈，主辅切换后将原始报告保存在 metrics.common_powered_lift。
response_sha256 始终指向原始物理回执。

切换前的归档复核采用与优化一致的 8°、48×5 单网格。在 P0.12 的 72 个主辅任务中，
18 个提前终止，2 个有其他约束违反。Common 下 30 个可行，Current 下 41 个可行。
该面板只用于检查标签敏感性，无法据此推断全局可行率或算法收益。

## 工作机启动

在已有克隆根目录使用交接的完整 40 位提交号。保留原有工作树、物理快照和结果目录。

```powershell
$sha = '<40位代码提交号>'
$work = 'D:\RA-LSBO\case-b-ablation-' + $sha.Substring(0,10)
git fetch origin dev/x57-architecture-case-b-current
if ($LASTEXITCODE) { throw 'Fetch failed' }
if (!(Test-Path -LiteralPath $work)) {
    git worktree add --detach $work $sha
    if ($LASTEXITCODE) { throw 'Worktree failed' }
}
powershell.exe -NoProfile -File "$work\experiments\x57_arch\run_case_b_ablation.ps1" -ExpectedSha $sha
if ($LASTEXITCODE) { throw 'Inspect Case B logs and receipts' }
```

- 启动器检查提交、物理快照、预算和四组策略的冷启动与暖启动。附加 -PrepareOnly 可只做这些检查。
- 最多 12 个并发任务，每个进程单线程。调度器在同一条轨迹内逐点更新。优化入口用 --case B --stage ablation --workers 12 --until 64。
- 结果保存在 D:\RA-LSBO\runs\x57-arch-b-ablation-<代码前10位>。每个节点上传到 results/x57-arch-b-ablation-<代码前10位>-n<N>，包含到该节点的累计历史。合并分析时不要重复累计。
- 查看 paired.csv 中的 ra_lsbo_improvement_pct、共同可行配对数和单方可行数。结合 checkpoints.csv、branches.csv 与 trajectories.csv 判断不同布局的访问、可行性和最优值。
- 网络异常时保留待上传队列，在后续节点及结束时重试。重启同一命令复用已结算任务。若有启动后未留下完整回执的任务，先检查对应 solver.log。四个远端提交核验通过后打印 VERIFIED_CASE_B_ABLATION 16 32 48 64。

---

以下为历史阶段与设计背景，当前启动以本页顶部为准。

# Case B · P0.13 low-speed grid and hardware checks

See [P0.12 replay and the 60-call P0.13 protocol](P013.md).
Run `run_p013.ps1` for 36 matched grid checks and 24 auxiliary hardware
variants. The additional low-speed grids have no effect on optimizer feedback.

# Case B · P0.12 nominal coverage

See [P0.11 results and P0.12 protocol](P012.md). Run `run_p012.ps1` for 72
paired dual evaluations across three payloads. Reuse 144 unchanged controls.
Report official and diagnostic feasibility separately. No BO dispatch.

# Case B · P0.11 combined main and auxiliary nacelle sensitivity

Run [P0.11](P011.md) directly with `run_p011.ps1`. It pairs 48 dual missions
with P0.9 and reuses 96 controls. P0.10 is optional and has no role in the
P0.11 launch. Standalone wingtip keeps 1.0, standalone DEP keeps 0.8 and
all six dual nacelles use 0.8. This study leaves RA-LSBO unchanged.

# Case B · P0.10 auxiliary nacelle exposure

Use `run_p010.ps1` for the [paired 48-call check](P010.md). Only the
effective wetted area of the auxiliary nacelles changes. P0.9 comparison
rows are read from the existing archive. No optimizer is run or modified.

# Case B · P0.8 and P0.9 design-space campaign

Run `run_p09.ps1` once for both stages. The [696-call protocol](P09.md)
includes 48 independent P0.8 checks and 648 P0.9 evaluations. Checkpoints
216, 504 and 648 are cumulative within P0.9. No optimizer is started.

# Case B · P0.8 held-out geometry and DEP exposure

See [P0.7 findings, P0.8 protocol and Windows instructions](P08.md).
Use `run_p08.ps1` or `--case B --stage validation --workers 12`.
This stage freezes the transfer models before 36 nominal missions and
12 separate DEP exposure controls. All responses remain diagnostic.

# Case B · P0.7 matched layout survey

See [P0.6 results, P0.7 protocol and Windows instructions](P07.md).
Use `run_p07.ps1` or `--case B --stage survey --workers 12`.
The 36-design survey reuses two P0.6 flights and dispatches 34 new missions.
The three-grid screens and transfer diagnostics do not feed the optimizer.

# Case B · P0.6 total auxiliary thrust and installation sensitivity

See [P0.5 findings, P0.6 protocol and Windows instructions](P06.md).
Use `run_p06.ps1` or `--case B --stage hardware --workers 12` to run 12
missions paired with four archived controls. Earlier stages follow below.

# Case B · P0.5 independent auxiliary current diagnostic

See [P0.4 results, P0.5 protocol and Windows instructions](P05.md).
Use `run_p05.ps1` or `--case B --stage current --workers 12` for 12 new nominal
missions with three low-speed controls. Official labels stay unchanged.
The stages below are historical.

# Case B · P0.4 auxiliary nacelle sensitivity

See [P0.3 results, P0.4 protocol and Windows instructions](P04.md).
Use `--case B --stage nacelle --workers 12` on this branch. Eight archived controls
and twelve new flights form twenty diagnostic cells. No BO dispatch or change to
the official stall screen. The earlier qualification and cost instructions below
are historical.

# Case B · P0.3 auxiliary mass and folded-rotor drag sensitivity

Use the [P0.3 workstation instructions](P03.md) for this development branch.
The new stage is `--case B --stage cost`. Running without arguments still selects
the older qualification study. P0.2 is complete. Do not redispatch it.

## P0.2 evidence and decision

The [P0.2 ledger and tables](https://github.com/Luyi1235/RA-LSBO/tree/9547f836b89c37ef26b885cbd42a0d798d952d4b/results/x57-arch-b-allocation-8a59299f38-n12)
contain 12 distinct charged calls with a peak of 12. All seven archive hashes were
checked. Rebuilding the four CSVs from the compressed records recovered 12 design
rows, 42 grid/policy rows, 123 solver rows and 952 drive rows. All recorded segment
solves converged. Five flights stopped on verified terminal-energy prefixes.
No stopped flight contributes an objective or low-speed comparison.

| P0.2 id | Area m² | Rotors | Stored Wh | Common speed 48×5 | Grouped speed 48×5 | Official outcome or violation |
|---|---:|---:|---:|---:|---:|---|
| 001 | 10.25 | 4 | 47274.97 | 32.259 | 31.824 | stall |
| 002 | 10.25 | 8 | 49162.43 | 32.348 | 31.493 | stall |
| 004 | 10.75 | 4 | 47646.08 | 31.544 | 31.059 | stall |
| 005 | 10.75 | 8 | 49545.06 | 31.652 | 30.828 | stall, SOC |
| 007 | 11.25 | 4 | 48033.22 | 30.904 | 30.439 | usable |
| 008 | 11.25 | 8 | 49937.45 | 31.008 | 30.206 | SOC, terminal energy |
| 010 | 11.75 | 4 | 48608.51 | 30.323 | 29.958 | usable |

Speeds are in m/s. Design 002 repeats P0.1 design 006 at the same candidate hash,
49162.431391 Wh and 32.347896 m/s. Across the seven complete flights the mean
auxiliary ESC input divided by total terminal power (mean of per-flight fractions)
increased from 5.60% to 34.06%. Grouped draw was 28–197 W below the common cap.
At 48×5 mean ΔCL increased from 0.0461 to 0.1237 and mean speed fell by 0.604 m/s.
All 21 paired grid checks improved in direction. These are seven flights with
repeated grid checks. The three grouped values for 002 were 31.3465, 31.4928 and
31.6308 at 40, 48 and 56 spanwise panels. Only 004 newly passed all three grids
and all other constraints. Preserve the common control and original 31.4 m/s limit
until there is a better validated low-speed model.

The best official dual result was 007 at 0.85358 kg/kWh, below the best observed
[qualification controls](https://github.com/Luyi1235/RA-LSBO/blob/a7f546c2f1244e1c21899c4f84c3b5ffe04d7e51/results/x57-arch-b-qualify-95ad20c3fc-n12/report.json)
of 0.86959 for wingtip and 0.91682 for distributed cruise at 41 kg. These designs
have different areas. No global ordering of optimized architectures follows.
IDs 003, 006, 009, 012 (all 12-rotor probes) and 011 (8 rotors) stopped early.
The slice supplies no evidence of an interior optimum in rotor count.

## P0.3 design

Going from 4 to 8 auxiliary rotors at 10.25, 10.75 and 11.25 m² added 1887.46,
1898.98 and 1904.23 Wh of stored energy. Respectively 98.46%, 98.40% and 98.39%
of the terminal-energy differences arose after ICA. Zero recorded auxiliary
drive power during those segments rules out continuing electrical draw by those
drives. It does not identify the aerodynamic or mass contributions.

Freeze the 10.25 and 11.25 m² pairs (001, 002, 007, 008) to span a stall-limited
slice and a slice with a usable design. For each, reuse the original m1d1 flight
and run m0d1, m1d0 and m0d0. The archived baseline is read from its pinned SHA-256
ledger and checked against the geometry, settings, mass model and energy balance.
Here m switches the auxiliary mass allowance including motor, mount/controller,
propeller and wire. Resize the wing with the applied mass. The main mass and
reference subtraction stay fixed. The d switch controls only the explicit stopped
rotor drag area (0.006 times disk area) after ICA. The flight model still contains
the auxiliary hardware, nacelles, active controllers, and wake computation.
Zero terms are sensitivity endpoints. All cells are excluded from BO.

For each energy metric E, use the following signed effects in Wh.

* Mass effect = [(E11 − E01) + (E10 − E00)] / 2
* Drag effect = [(E11 − E10) + (E01 − E00)] / 2
* Interaction = E11 − E10 − E01 + E00

The first two sum to E11 − E00. Report interaction separately. Missing completion
leaves the block's contrasts blank. For each area compare the 8-minus-4 difference
of the two effects with the observed gap. The remaining E00 difference contains
all other changes, including propulsion operation and possible nacelle effects.
A dedicated aerodynamic audit is needed before assigning it to nacelle drag.
The diagnostic cannot establish calibrated masses, a validated drag coefficient
or a new optimum. Review these results before releasing any optimization.

# Case B · P0.2 low-speed allocation diagnostic

Run `experiments/x57_arch/run.py --stage allocation --case B --workers 12` with the
P0.1 workstation interpreter. Add --prepare-only to generate and check the plan without
MDA. This diagnostic does not start an optimization or qualify an optimizer. The
default without arguments is still the old qualification stage.

The 12 flights form the Cartesian product of areas 10.25, 10.75, 11.25 and 11.75 m²
with 4, 8 or 12 auxiliary propellers. All other design coordinates come from P0.1
task 006, including 41 kg payload. New position 002 repeats that design because its
live flight conditions are required for the secondary low-speed evaluations. Compare
against the archived 49162.43139 Wh and 32.3478958 m/s. Reproduction tolerances
are 0.01 Wh and 1e-5 m/s. The result commit for that reference is
a7f546c2f1244e1c21899c4f84c3b5ffe04d7e51.

The official evaluator runs unchanged. When the powered lift screen has an admissible
point, compare its common design RPM fraction to a second allocation on the same
aircraft. Compute mean actual DER angular velocity divided by design angular velocity
in each group. Normalize both by the larger group fraction and scale jointly via the
original screening routine. This preserves the observed group speed proportion.
Recompute blade loads at 31.4 m/s, 8 degrees, minimum mission SOC, and at most the
original selected electrical draw. No motor exceeds its design RPM in this test.
Compare actual draw in power_split.csv, since this is an equal cap, not guaranteed
identical electrical consumption. No control is selected by looking at its lift benefit.

Each fully paired flight uses wake on/off at 48x5, 40x5 and 56x5 for both policies.
This includes the original 48x5 pair and up to five supplementary pairs, without
charging them as extra full missions. Do not use these timings as baseline optimization
timings. A sign change across grids is reported as grid_sensitive. Retain the original
quarantine bands. Missing comparisons and energy stops give no secondary stall label.
The archived primary label, energy and feasibility cannot be changed by this diagnostic.
The estimates use attached flow without low-speed trim or separation and do not
constitute a validated maximum lift or an approved control schedule.

Read matrix.csv for primary feasibility, other violations and the two grid decisions.
shadow_only_pass counts complete points with all other constraints met, no primary
quarantine, a stall failure on all three common grids and a pass on all three
secondary grids. It is diagnostic only. Check report.json for anchor_reproduced and
errors. The archive is published even if these two checks then flag a review.
There is no automatic release to ablation. Review competition in kg/kWh and
constraint margins as well as feasibility before considering a new protocol.

# X-57 derivative P0.1 · auxiliary drive voltage qualification

This is a development study. The existing Case A and Case B archives remain independent.
The new model and the old model do not define interchangeable objective evaluations.

## Workstation

Use a clean checkout of this commit. Keep the verified physical snapshot at
`D:\RA-LSBO\x57-qualification-v1-final\physical-base` with the existing Rcaide_vsp environment
(RCAIDE_LEADS 1.2.1). The external GP methods additionally use the existing x57-baseline-py311
interpreter, configurable with --external-python. Open this folder's run.py directly in PyCharm.
A run without arguments executes just the four Case B rechecks at the original positions
003, 006, 009 and 012. Keep the prior qualification directory under D:\RA-LSBO\runs.
If it is unavailable, fetch the results/x57-arch-b-qualify-3c5895e559-n12 Git branch into
the same clone. The script verifies the original compressed ledger SHA256, candidate identities,
mission settings, hardware and control completion before launch. Missing or mismatched inputs
stop the study before dispatch. No old dual-family record enters the new qualification table.

From the repository root, issue one command at a time.

```powershell
$py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
$entry = 'experiments\x57_arch\run.py'
& $py -B -u $entry --case B --stage qualify --workers 12 --prepare-only
& $py -B -u $entry --case B --stage qualify --workers 12
& $py -B -u $entry --case B --stage ablation --workers 12 --until 64
& $py -B -u $entry --case B --stage external --workers 12 --until 64
```

Review the physical gate before releasing optimization. Execute Case A later by switching
--case B to --case A in the same sequence. Each case has its own gate. No automatic transition
between stages. A run may resume using the same commit, output location, worker limit and stage.
Increasing --until does not change the 64-evaluation policy horizon. The coordinator replays
decisions and reuses verified receipts. A claimed but incomplete physical task needs inspection.
Do not clear task directories. Solver logs are under tasks/<seed>/<arm>/<index>/solver.log.

## Design contract

* Three installed families, wingtip cruise, distributed cruise and tip cruise plus a separate
  4/8/12-rotor auxiliary group. The latter uses distinct motor, ESC and rotor histories.
  Its independent commands apply to DER and ICA. Other mission segments use stopped rotors
  with residual drag. The separate powered low-speed check still tests installed capability
  under the existing power envelope. Keep the 31.4 m/s screening limit.
* 520 canonical discrete combinations before clearance screening. Twenty continuous coordinates
  in B and nineteen in A, with conditional activation. Section t/c follows the selected airfoil.
  The kink parameter sets intermediate chord. Geometry uses the projected span and area.
  Winglet fraction is inclined panel length divided by projected semispan. Rotor clearances
  are spanwise screens only. Inspect the recorded geometry before using it for engineering claims.
* The reference nonwing mass contains 41 kg of payload. The study uses 1115 kg plus payload,
  a relative installed mass adjustment and the resized wing. Component scaling, auxiliary design
  point, cable allowance and folded drag in domain.ASSUMPTIONS are preliminary sensitivity
  assumptions. No validated component weight, trim-moment, aeroelastic or certification claims.
  The 47.5 nmi parameter applies to the cruise segment. All segments enter the mission energy.
* B maximizes payload kg per stored mission kWh, with 20.5 to 61.5 kg payload.
  A minimizes stored mission Wh with 41 kg payload. Only usable designs can become incumbents.
  The existing terminal energy stop, missing objective handling and stall quarantine apply.

## Qualification and interpretation

12 positions, four per layout at the reference payload. Case B reuses the eight untouched
controls from 8edf511ed8d3dbbf12ae4e26b1e3136fab55b7bf and charges four new calls.
Case A still requires 12 fresh calls. The report suffix n12 counts positions.
The calls.jsonl.gz file and worker peak refer only to the new dispatches.
Check for VERIFIED_X57_ARCH qualify 12 4 followed by PUBLISHED and inspect the gate in report.json.
A failed gate is also published. No subsequent stage is launched by qualification.

### Voltage convention

In P0 the auxiliary command was applied directly as ESC duty. In the P0 DER fixture,
a 0.93 duty on a 537.6 V motor controller input implies 499.968 V across a motor
designed for 268.8 V. The initial trial can be reconstructed in watts as
`30 + (537.6/0.95)*(2*0.5*675.7669746702221 + 8*0.93*23.664894852186908)`.
The archived 482078.26 W was a rejected trial. Only completed, audited segments support
claims about actual electrical demand.

P0.1 defines the two coordinates as motor design voltage fractions. At each iteration,
`duty = command * motor.nominal_voltage / esc.inputs.voltage` uses the actual model fields.
Out-of-range requests fail explicitly. The original default DER and ICA duties therefore
become 0.465 and 0.470 for this installation. Main throttle is still solved in trim.
Battery limits, rotor geometry, current unknowns and nonlinear solver settings are unchanged.
The physical interpretation of the control coordinates has changed. Do not pool dual-family
observations from P0 with P0.1.

Check segment_trials.csv for first requested settings and solver outcomes. Verify controller
duty, measured model voltage, rotation speed and electrical draw per auxiliary propulsor in
auxiliary_drives.csv. A missing phase is unobserved. A recorded stopped phase requires zero
power and explicit residual drag. The nominal motor voltage is separate from the nominal
battery pack voltage and the model's DC link voltage.

### Interpreting the matched probes

Three winglet-off areas
(10.25, 12, 14 square metres) and one winglet-on counterpart at 12. Inspect probes.csv,
area_slices.csv and the hardware records. The gate requires at least one completed,
non-quarantined observation per family. This does not imply each family is feasible.
The middle-area comparison is undefined if any point in its triple is infeasible.
Three points cannot establish multimodality. Review any uncompetitive family, systematic
monotonicity or invalid physics before committing to the comparisons. Qualification data
are excluded from BO training and the paired budgets.

For each of six development seeds the first eight screened points are common (3/3/2 rotated).
The four-arm stage charges 240 calls through 16 and 1392 through 64, including 48 initial calls.
Each new checkpoint after 16 adds 384. RA-LSBO is compared to three variants.

| Arm | Changed mechanism |
| --- | --- |
| no_partial_energy | Train the energy response with complete records only. Completion labels remain available. |
| local_risk | Isolate completion, energy and five engineering margin models by canonical branch. Performance representation stays shared. |
| no_risk_head | Remove the completion weight and use exact completed terminal margins. Keep native engineering constraints. |

The external stage reuses the same shared records and RA-LSBO trajectory from the completed
ablation stage. LogCEI, SCBO, mixed GA and random search add 1344 calls. Use fresh
independent seeds for subsequent confirmatory claims if this study guides model changes.

## Outputs

Each stage saves progress.json locally under D:\RA-LSBO\runs\x57-arch-<case>-<stage>-<code10>.
Default publication creates immutable results/x57-arch-<case>-<stage>-<code10>-n<N>
branches at N=12 for qualification or 16/32/48/64 for optimization.
Check PUBLISHED and the remote commit. --no-push keeps the evidence local.
Raw per-task directories remain on the workstation. The compressed ledger contains only calls
charged to the stage. External summaries additionally reference the ablation archive.

* checkpoints.csv and trajectories.csv record feasibility, performance and timing.
  paired.csv uses mean per-seed relative improvement among jointly feasible pairs.
  The counts of unpaired runs and single-method successes are reported separately.
* boundary.csv records normalized nearest-bound distances for active variables only.
  Exact tolerance is 1e-8 of the range. The 1% and 5% bands are descriptive, with
  payload and operating parameters separate. No interior preference, incumbent replacement
  or exclusion based on distances. Active engineering constraints are distinct from box bounds.
* branches.csv reports visits, first-visit usability and best observed feasible performance.
  Sampled branch maxima alone do not identify local optima. Compare distinct competitive
  families and repeatability across seeds before claiming multiple optima.
* seed-*.svg shows equal-scale wing and transverse rotor schematics for the initial and
  current RA-LSBO best feasible designs. If the initial set lacks feasible designs,
  the left plot is an explicitly labelled unevaluated reference. These are not CAD exports.
