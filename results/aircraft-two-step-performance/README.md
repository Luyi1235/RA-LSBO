# PR150 two-query acquisition results

All 96 prefixes completed in 55.2 seconds with 12 single-thread workers configured. There were 288 trajectories and 576 replay decisions, with zero calls to aircraft simulation or RCAIDE. All 96 A first selections and completion probabilities matched the prior audit. Both queries ran on every prefix and within each trajectory the candidates were distinct. When B and C selected the same first point, their second selections and scores matched. Thirteen existing acquisition and timing tests passed.

| Condition | Initial points | Prefixes | B vs A wins / ties / losses | C vs B wins / ties / losses | No feasible A / B / C | Target hits A / B / C |
| --- | ---: | ---: | --- | --- | --- | --- |
| Headwind | 8 | 24 | 1 / 19 / 4 | 2 / 22 / 0 | 4 / 5 / 5 | 0 / 0 / 0 |
| Headwind | 16 | 24 | 1 / 19 / 4 | 0 / 23 / 1 | 0 / 0 / 0 | 1 / 1 / 1 |
| Payload | 8 | 24 | 4 / 18 / 2 | 4 / 20 / 0 | 2 / 3 / 2 | 1 / 1 / 1 |
| Payload | 16 | 24 | 2 / 21 / 1 | 0 / 23 / 1 | 0 / 0 / 0 | 2 / 2 / 2 |

Terminal wins first compare feasibility, then best feasible Wh. Both infeasible is a tie. Target attainment includes the shared prefix. Each strategy recorded one new target hit on the 16-point headwind prefixes. The payload hits were all present in the shared prefixes. Two-call lookahead helped relative to B in some 8-point starts and lost in one 16-point start in each condition. The separate cold and already-feasible results, missing terminal objectives and capped arrival-time contrasts are retained in the CSVs.

Every seed and pool in this replay was used in the preceding PR150 diagnostic and belongs to the mechanism development data. The 8- and 16-point prefixes for a given seed use the same finite pool and nested initial observations. The two start sizes are reported separately. C uses coarsened feedback cells and a factorization of the timing, engineering feasibility and energy posteriors. Its fantasy updates keep hyperparameters fixed and use timing only for aborts. Actual observed feedback is refit under the shared B/C model.
