# X-57 stall constraint and joint ranking replay

864 replay steps through evaluation 128. 0 candidate or phase mismatches. 0 new RCAIDE calls.

Six formal seeds were replayed under full RA-LSBO. Seed 130363 was also replayed under both specified ablations and the exact-energy switch after evaluation 64.

Stall margin is stall speed minus 31.4 m/s. Positive values violate the constraint. The GP mean and standard deviation are reported in m/s. The complete archive outcomes determine the best feasible energy. Decision explanations use matching proposals and phases.

A competitive alternative has at least half the selected joint acquisition (log gap ≤ ln 2). This is a descriptive cutoff. A factor is pivotal in a pair when removing that term alone would give the alternative a higher score, with the candidate pool held fixed. Several factors can be pivotal together. The raw rank precedes local optimization. `local_start` identifies points used to launch a fixed-branch search. `local_generated` identifies candidates added by that search.

Maximum absolute replay-minus-archive score difference was 0.

## Seed 130363

| Policy | First p(stall feasible) < 0.5 | First measured violation | Risky selected points | Competitive other configuration at risky steps | Competitive higher stall feasibility at risky steps | Pivotal factors versus higher stall feasibility |
|---|---:|---:|---:|---:|---:|---|
| no_cross_branch_completion | 58 | 34 | 51 | 23 | 18 | log_completion (10), logEI (9) |
| no_partial_energy | 58 | 46 | 4 | 3 | 2 | logEI (2) |
| partial_energy_until_64 | 52 | 34 | 73 | 73 | 33 | logEI (16), log_energy (8), log_completion (7) |
| ra_lsbo_energy_interval | 52 | 34 | 73 | 68 | 36 | logEI (24), log_energy (7), log_completion (6) |

## Focus comparisons

The table compares the selected score against the highest-scoring candidate with higher stall feasibility in the same final pool.

| Policy | Evaluation | Selected stall probability | Measured margin (m/s) | Alternative stall probability | Log score gap | Largest advantage | Pivotal terms |
|---|---:|---:|---:|---:|---:|---|---|
| no_cross_branch_completion | 33 | 0.970 | -2.867 | 0.986 | 1.915 | logEI | — |
| no_cross_branch_completion | 48 | 0.605 | — | 0.609 | 0.1836 | logEI | — |
| no_cross_branch_completion | 64 | 0.432 | -0.010 | 0.723 | 0.1429 | log_completion | log_completion |
| no_cross_branch_completion | 68 | 0.596 | — | 0.599 | 0.2046 | logEI | logEI |
| no_cross_branch_completion | 69 | 0.402 | -0.009 | 0.657 | 0.01789 | log_completion | log_completion |
| no_cross_branch_completion | 96 | 0.472 | 0.055 | 0.594 | 0.9947 | logEI | logEI |
| no_cross_branch_completion | 120 | 0.384 | 0.027 | 0.434 | 0.5736 | log_completion | log_completion |
| no_cross_branch_completion | 128 | 0.442 | 0.024 | 0.819 | 0.7934 | logEI | logEI |
| no_partial_energy | 33 | 0.977 | -2.743 | 0.986 | 1.635 | logEI | — |
| no_partial_energy | 48 | 0.804 | -1.112 | 0.979 | 6.302 | logEI | logEI |
| no_partial_energy | 64 | 0.952 | -0.003 | 1.000 | 0.8147 | logEI | logEI |
| no_partial_energy | 68 | 0.698 | — | 0.808 | 1.129 | logEI | logEI |
| no_partial_energy | 69 | 0.703 | -0.046 | 0.744 | 0.5829 | logEI | logEI |
| no_partial_energy | 96 | 0.585 | 0.132 | 0.819 | 0.4735 | logEI | logEI |
| no_partial_energy | 120 | 0.786 | -0.035 | 0.881 | 2.03 | logEI | logEI |
| no_partial_energy | 128 | 0.832 | 0.043 | 0.957 | 2.494 | logEI | logEI |
| partial_energy_until_64 | 33 | 0.971 | -2.685 | 0.986 | 1.911 | logEI | — |
| partial_energy_until_64 | 48 | 0.613 | -1.372 | 0.614 | 3.266 | logEI | — |
| partial_energy_until_64 | 64 | 0.378 | 2.137 | 0.478 | 1.339 | logEI | — |
| partial_energy_until_64 | 68 | 0.511 | — | 0.511 | 1.669 | logEI | — |
| partial_energy_until_64 | 69 | 0.364 | 2.361 | 0.425 | 1.338 | logEI | logEI |
| partial_energy_until_64 | 96 | 0.272 | 2.052 | 0.276 | 0.004104 | log_completion | log_completion |
| partial_energy_until_64 | 120 | 0.240 | 2.305 | 0.256 | 0.9672 | logEI | logEI |
| partial_energy_until_64 | 128 | 0.224 | 1.997 | 0.392 | 2.545 | logEI | logEI |
| ra_lsbo_energy_interval | 33 | 0.971 | -2.685 | 0.986 | 1.911 | logEI | — |
| ra_lsbo_energy_interval | 48 | 0.613 | -1.372 | 0.614 | 3.266 | logEI | — |
| ra_lsbo_energy_interval | 64 | 0.378 | 2.137 | 0.478 | 1.339 | logEI | — |
| ra_lsbo_energy_interval | 68 | 0.508 | -0.252 | 0.511 | 2.36 | logEI | — |
| ra_lsbo_energy_interval | 69 | 0.387 | 2.316 | 0.397 | 0.007683 | log_completion | log_energy, log_completion |
| ra_lsbo_energy_interval | 96 | 0.298 | 1.290 | 0.503 | 2.004 | logEI | logEI |
| ra_lsbo_energy_interval | 120 | 0.232 | 2.077 | 0.294 | 0.1485 | logEI | logEI |
| ra_lsbo_energy_interval | 128 | 0.201 | 1.880 | 0.215 | 0.0394 | log_energy | logEI, log_energy |

The candidate table includes all top-five entries and both requested alternatives wherever available. Measured outcomes are attached only to the evaluated design.

## Interpretation of seed 130363

The full policy assigned the selected point at evaluation 34 a stall feasibility probability of 0.990, then measured a +7.026 m/s violation. At evaluation 52 it selected a point with a probability of 0.489 after fitting the stall GP to 31 observations. The measured margin was +1.664 m/s. This was the first selected point below 0.5 in the replay window. At evaluations 65?96 and 97?128 the full policy selected 31 and 32 points below 0.5, respectively, and measured 31 and 32 violations.

At evaluation 52 the highest-scoring alternative with better predicted stall feasibility used a different configuration and had probability 0.563. Its acquisition was 71% of the selected point's. The selected point gained 0.273 in log energy feasibility, 0.152 in logEI, and 0.061 in log completion probability, and lost 0.141 in log stall feasibility. These gains jointly explain its lead. At step 55, removing logEI alone would reverse the ranking. At steps 56 and 69, removing either the energy or the completion term alone would reverse the ranking against the corresponding higher-stall-probability alternative.

Across the 73 full-policy selections below 0.5, 36 had a higher-stall-probability alternative within a factor of two in acquisition. Another 37 had no such alternative within that cutoff. Among the 36 comparisons, logEI was pivotal 24 times, energy feasibility 7 times, and completion probability 6 times. These counts can overlap. The exact-energy switch after evaluation 64 also had 73 selections below 0.5 over the full window, which includes the identical prefix. Full RA's best feasible energy improved from 45,346.38 Wh at evaluation 64 to 45,079.44 Wh at evaluation 96 and remained there at 128.

The reconstructed scores match the archive at all replay steps. The audit did not identify a mismatch in the stall margin sign, fitted sample count, or score combination. The comparison removes terms from the observed final pool to attribute recorded score differences. Different acquisition rules can also change how the pool is generated.
