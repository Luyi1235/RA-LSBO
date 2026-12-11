# PR150 feasibility-first EI replay

The replay finished in 58.8 seconds with 12 single-thread worker processes configured. It evaluated 192 new policy trajectories with 384 decisions and reused 288 archived A/B/C trajectories. All 96 prefixes were retained. No aircraft simulation or RCAIDE calls were made. All 16 targeted tests passed. The run also checked the archived trajectory outcomes and verified that the two new arms made identical second selections whenever their first selections matched.

| Condition | Initial points | Initial feasible | n | Single EI vs B W/T/L | Two-step EI vs single EI W/T/L | Two-step EI vs A W/T/L |
| --- | ---: | --- | ---: | --- | --- | --- |
| Headwind | 8 | Zero | 13 | 4/8/1 | 1/12/0 | 1/12/0 |
| Headwind | 8 | At least one | 11 | 0/9/2 | 2/9/0 | 0/11/0 |
| Headwind | 16 | Zero | 4 | 0/3/1 | 0/4/0 | 0/4/0 |
| Headwind | 16 | At least one | 20 | 0/20/0 | 0/20/0 | 0/16/4 |
| Payload | 8 | Zero | 9 | 2/5/2 | 0/8/1 | 1/7/1 |
| Payload | 8 | At least one | 15 | 2/12/1 | 1/14/0 | 3/11/1 |
| Payload | 16 | Zero | 1 | 0/1/0 | 0/1/0 | 0/1/0 |
| Payload | 16 | At least one | 23 | 0/23/0 | 0/22/1 | 2/19/2 |

W/T/L compares whether a feasible point was found and then the lowest feasible energy in the augmented history. Two infeasible endpoints tie. Wh differences are left policy minus right policy and are reported only for paired feasible endpoints. Both kinds of comparison keep their respective denominators. The table below gives the number that first became feasible by query one and by query two in the zero-feasible groups. For the already-feasible groups, first attainment was in the shared history and the endpoint no-feasible rate was zero across all arms.

| Condition | Initial points | n | A first by 1/2 | B first by 1/2 | Single EI first by 1/2 | Two-step EI first by 1/2 | No feasible A/B/Single/Two-step |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| Headwind | 8 | 13 | 7/9 | 6/8 | 7/9 | 7/10 | 4/5/4/3 |
| Headwind | 16 | 4 | 3/4 | 4/4 | 3/4 | 4/4 | 0/0/0/0 |
| Payload | 8 | 9 | 5/7 | 4/6 | 5/7 | 6/6 | 2/3/2/3 |
| Payload | 16 | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 0/0/0/0 |

The two-step policy found one additional feasible endpoint in the 8-point headwind cold starts and one fewer in the 8-point payload cold starts, compared to single-step EI. Every arm attained the report threshold on the same number of prefixes within each condition and start size. The PR150 seeds and candidate pools are mechanism development data. The nested starts share observations and do not form independent repeats.

[`summary.csv`](summary.csv) includes group sizes, rates without a feasible design, arrival counts, feasible terminal energy means and medians, and paired Wh differences. [`paired.csv`](paired.csv) keeps every seed and contrast. [`trajectories.csv`](trajectories.csv) records the actual arrival positions and terminal Wh for each arm. [`steps.csv`](steps.csv) records the model scores, incumbents and selected feedback.
