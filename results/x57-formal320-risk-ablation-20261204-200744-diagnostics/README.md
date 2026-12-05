# X-57 Formal320 risk ablation: offline diagnostics

Batch: x57-formal320-risk-ablation-20261204-200744.
Frozen code: 18c30eb18532c58b31f7aa5ac632fda5d4c23adc.
Full RA reference: fca0e5748b498bf40863374bd5318846ae784a13.

The same-history audit replays evaluations 33 through 128 on the six archived full RA trajectories. Predictions use only earlier observations and are recorded before joining each candidate's feedback. Brier scores use known labels only. Branch sample counts are recorded for each step. The scores describe designs visited by full RA.

The seed 130363 case covers full RA, no_partial_energy, and no_cross_branch_completion through evaluation 128. Missing selection-time probabilities and unknown completion labels are blank. The parent commit retains the six-seed checkpoint comparison for the two completed ablations.

No new RCAIDE calls were made for this audit. This snapshot does not include the unfinished no_risk_head run.
