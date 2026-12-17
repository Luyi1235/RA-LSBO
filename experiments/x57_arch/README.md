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
