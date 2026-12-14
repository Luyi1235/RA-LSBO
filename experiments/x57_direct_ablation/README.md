# X-57 Case A | Direct ablations

Run this development pilot with the existing Rcaide_vsp environment in a clean worktree. Close other physical campaigns first. In PyCharm select run.py and supply the parameters shown below. Without --physical the launcher checks inputs only.

```powershell
& 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe' -B -u .\experiments\x57_direct_ablation\run.py --physical --workers 12
```

The existing durable runner limits concurrent work to 12 single-thread slots across 18 sequential trajectories. It prints per-task progress, writes progress.json, checks identities on resume and automatically publishes a complete run. Use the identical command to resume. Inspect started jobs with missing responses before taking action. Do not clear the ledger or relaunch an unresolved task manually.

## Protocol

Direct code c97fa131ca65937698360a0084456dc4ed88a924, archived results f01a6f89b3ee10d56b0c35aa99c7a89b7dca24df. The launcher verifies shared hashes, reference summaries, physical settings and exclusions. The existing 336 online Direct records enter only the reports. Six development seeds reuse eight shared initial observations each. Each of three new arms independently selects 56 subsequent designs per seed for 1008 new RCAIDE calls. Keep the planning budget at 320 and stop at 64. Mission cruise segment 47.5 nmi, terminal cap 47000 Wh, stored energy target 47500 Wh, stall limit 31.4 m/s.

All arms retain Direct's VAE, active masks, non-energy engineering GPs, direct stall GP, cold local search, EI and mean switch at call 33, prechecks, shared quarantine and billing. No changes to physical simulation or eligibility.

* no_partial_energy retains the two energy stages. Both numerical cruise observations and remaining bounds from incomplete evaluations are masked. Completion labels remain observable.
* no_cross_branch zeros between-branch covariance in completion, cruise and remaining energy models at both fit and prediction. Branch means the exact canonical discrete configuration. Within-branch covariance stays intact. The VAE and ordinary engineering GPs are shared by design. This tests borrowing in the added risk models only.
* no_risk_head removes completion from cold and performance scoring, and uses one aggregate terminal-energy GP with exact completed observations only. This is a joint ablation of the added risk mechanisms. It retains engineering constraints and must not be labeled original LSBO. Its effect cannot be attributed to any one factor.

## Reporting

Checkpoints 8, 16, 24, 32, 48 and 64. In paired_N.csv positive energy and time gains favor Direct. Energy comparisons require both trajectories to have a feasible design. Missed target times count as N+1 for the restricted time comparison, with hit counts and shared-initialization hits reported separately. Primary endpoints are first target hit and best feasible Wh at 64. Secondary endpoints include mean positive savings below target over calls 9 onward, and first feasible time for zero-initial-feasibility trajectories. Only one seed has zero initial feasible designs. The score deletion diagnostics do not measure counterfactual outcomes. Compare all six paired differences, their mean and median, and the early trajectories. This pilot alone cannot establish independent confirmation or external superiority.

Output folder D:/RA-LSBO/runs/x57-direct-ablation-<first ten characters of code SHA>. The results branch uses the same name under results/. Read report.json, paired_64.csv, per_seed_64.csv and predictions_64.csv. Optional local checks use python -B -m unittest experiments.x57_direct_ablation.test_protocol.
