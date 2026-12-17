# X-57 derivative P0 · transport before energy

This is a development study. The existing Case A and Case B archives remain independent.
The new model and the old model do not define interchangeable objective evaluations.

## Workstation

Use a clean checkout of this commit. Keep the verified physical snapshot at
`D:\RA-LSBO\x57-qualification-v1-final\physical-base` with the existing Rcaide_vsp environment
(RCAIDE_LEADS 1.2.1). The external GP methods additionally use the existing x57-baseline-py311
interpreter, configurable with --external-python. Open this folder's run.py directly in PyCharm.
A run without arguments only executes the 12 Case B qualification calls.

From the repository root, issue one command at a time.

```powershell
$py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
$entry = 'experiments\x57_arch\run.py'
& $py -B -u $entry --case B --stage qualify --workers 12 --prepare-only
& $py -B -u $entry --case B --stage qualify --workers 12
& $py -B -u $entry --case B --stage ablation --workers 12 --until 16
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

12 separate evaluations, four per layout at the reference payload. Three winglet-off areas
(10.25, 12, 14 square metres) and one winglet-on counterpart at 12. Inspect probes.csv,
area_slices.csv and the hardware records. The gate requires at least one completed,
non-quarantined observation per family. This does not imply each family is feasible.
The middle-area comparison is undefined if any point in its triple is infeasible.
Three points cannot establish multimodality. Review any uncompetitive family, systematic
monotonicity or invalid physics before committing to the comparisons. Qualification data
are excluded from BO training and the paired budgets.

For each of six development seeds the first eight screened points are common (3/3/2 rotated).
The four-arm stage charges 240 calls through 16 and 1392 through 64, including 48 initial calls.
Each new checkpoint after 16 adds 384. Direct is compared to three variants.

| Arm | Changed mechanism |
| --- | --- |
| no_partial_energy | Train the energy response with complete records only. Completion labels remain available. |
| local_risk | Isolate completion, energy and five engineering margin models by canonical branch. Performance representation stays shared. |
| no_risk_head | Remove the completion weight and use exact completed terminal margins. Keep native engineering constraints. |

The external stage reuses the same shared records and Direct trajectory from the completed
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
  current Direct best feasible designs. If the initial set lacks feasible designs,
  the left plot is an explicitly labelled unevaluated reference. These are not CAD exports.
