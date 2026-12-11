# PR150 abort energy results

Both experiments retain all 96 mechanism development prefixes. The 8- and 16-point starts for each seed use the same 48-point candidate pool. Counting each condition and seed pool once gives 2,304 candidate positions. In headwind, 1,024 of 1,152 candidates aborted. In payload, 960 of 1,152 aborted. All 1,984 aborted candidates supplied valid bounds. Across them, the largest absolute error between the phase integral at the observed stop time and the reported bound was 4.1e-10 Wh rounded up.

The first-query audit has 192 rows across both archived policies. Single-step EI selected 38 stops and two-step EI selected 35. All supplied bounds. With the first choice held fixed, adding the bound changed the second choice on three single-step and one two-step trajectory. In the 27 warm single-step stop cases, the mean change in the selected point's predicted EI was +106.36 Wh. The corresponding 26 warm two-step cases averaged +137.60 Wh. In cold cases the score is probability and EI in Wh is blank. The actual second-query energy difference averaged zero in the 14 single-step and 16 two-step pairs with two feasible points. All four changed decisions were outside that both-feasible subset. One single-step case (payload seed 29060500, 8 initial points) changed from feasible to infeasible despite a +55.79 Wh rise in predicted EI. The other three changes left the selected second point infeasible. See the [full audit](audit/stop_feedback_audit.csv) and [bound cases](audit/stop_feedback_with_bound.csv).

| Comparison (left minus right) | First changed | Second changed | Win / Tie / Loss | Both feasible | Mean terminal Wh difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing two-step vs single-step | 36 | 34 | 4 / 90 / 2 | 89 | -78.74 |
| Updated two-step vs existing two-step | 13 | 12 | 0 / 95 / 1 | 90 | +20.63 |
| Updated two-step vs single-step | 40 | 35 | 4 / 89 / 3 | 89 | -57.88 |

Each comparison has 96 prefixes. Terminal order ranks feasible above infeasible and then ranks lower best feasible energy higher. Two infeasible endpoints tie. All three arms found a first feasible design by query two on 21 of the 27 cold starts. Single-step found 16 by query one and both two-step versions found 18. All 69 warm starts already had a feasible design. Every arm had six infeasible endpoints. The one updated two-step loss relative to the original two-step arm was payload seed 29060700 with 16 initial observations, with +1,856.49 Wh. The updated forecasts changed decisions only in warm starts. All reported data come from the same previously used finite pools, so these are paired mechanism results.

The audit and replay finished in 28.8 and 32.6 seconds respectively with the worker cap set to 12. Eighteen related tests passed. No aircraft simulation or RCAIDE calls were made. The [paired results](paired.csv), [group summaries](summary.csv) and [decisions](steps.csv) retain individual outcomes.
