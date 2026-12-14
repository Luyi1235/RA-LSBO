# X-57 Case A branch boundary pilot

Development experiment for risk-aware latent-space BO. The estimand is usable energy improvement per charged call. A higher feasible fraction earns no reward by itself.

## Protocol

Use the existing Rcaide_vsp Python 3.9 environment from a clean checkout. Run only after other physical campaigns release the workspace lock. The default invocation prepares inputs only.

```powershell
& 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe' -B -u .\experiments\x57_branch_boundary\run.py --physical --workers 12
```

The existing launcher verifies initialization and physical assets, writes progress.json, checks intent identity on resume and publishes the complete report and ledgers to results/x57-branch-boundary-<code SHA prefix of 10 characters>. Use the same command for resume. A started call with unresolved status requires inspection. Never remove its intent. Output is in D:/RA-LSBO/runs under the result name.

Six development seeds, two trajectories each, eight archived common evaluations each seed, then 56 new evaluations per trajectory. There are 672 new calls. Use the 320-call scheduler, stop at 64. Cruise segment 47.5 nmi, stall proxy limit 31.4 m/s, terminal output energy cap 47000 Wh, storage consumption target 47500 Wh. Physical feasibility and numerical quarantine remain identical to multirisk. Both arms share the residual risk model, hierarchical completion and stage energy feedback, representation, EI and original cold policy. Select no seeds by outcome.

## Branch search

For each discrete branch represented in the initial BO pool, start from its best joint-score point. Transfer the shared active coordinates from the incumbent and the lowest complete objective observed, even if that second anchor violated a constraint. Keep branch-specific coordinates and masks. Scan four fractions along each segment. On predicted stall mean sign changes, take five surrogate bisections. Check cheap constraints, history and exclusions before admitting designs. Retain at most two extra designs per branch, maximizing joint and optimistic scores. This procedure approximates an opportunity within a sampled branch. It cannot certify a branch optimum or cover branches absent from the pool.

With g = stall proxy minus limit, write z = -E[g]/sd[g]. The optimistic score ranks designs with z >= -1 by log EI plus all other log probabilities. Stall enters through this one-sided confidence condition. The joint score also adds log Phi(z), without the condition. The one-standard-deviation setting is a development hypothesis, not a calibrated guarantee. Both arms allocate the two local slots by the optimistic score with the existing outsider reserve. Use joint slots if too few branches qualify. Local continuous optimization retains the full joint score. Keep raw and local points for the final decision.

* profile uses the full joint score to make the final decision.
* boundary uses the optimistic score to make the final decision. Revert to joint if no point qualifies.

For identical histories only final ranking differs. After divergence all models and pools are updated independently. No change to the physical acceptance rule. Archived residual and direct runs are secondary comparisons, with no online data passed into the new optimizers. Profile compared with residual measures combined pool augmentation and slot allocation.

## Readout

Primary paired comparison is boundary vs profile. Also compare both with direct and residual at 8, 16, 24, 32, 48 and 64. Report first usable target hit including initialization and best usable Wh at 64. Misses are shown separately and assigned checkpoint + 1 only for restricted time differences. Report missing feasible runs rather than inventing a terminal objective. A positive difference favors the left arm. Check individual outcomes, means, medians and ties. A speed/quality tradeoff is mixed evidence. Compare with the stronger historical method on each measure before deciding on a larger run.

For each t from 9 onward, record max(0,47500 - best feasible energy up to t), zero until a qualifying design exists. Average over calls to reward early and sustained improvements below target. The curve score supplements the two primary outcomes. Count switch gains only on strict incumbent improvements across distinct discrete branches. The first feasible design has no preceding finite incumbent. Late refers to 33 onward. Predictions include actual origin, slot changes and shadow rankings. Counterfactual outcomes are unknown.

## Development evidence

The heldout.py script reuses the frozen archive loaders and fits from the lookahead study. Give an output directory as the sole argument. It replays 36 fits (six seeds, two histories, prefixes 16/32/48). Each is scored with two stall models on five other-seed rosters, excluding previously observed identities. All six seeds recur. The resulting 180 comparisons per model are dependent. The roster uses historical online actions and does not simulate new trajectories, local search or the new candidate expansion.

In the residual model, optimistic vs joint first choices improved realized one-step gain by 49.67 Wh on average, with 22 wins and 12 losses. The direct model difference was -48.88 Wh. The retrospective best gain within the admitted two branches increased by 119.16 Wh for residual. That diagnostic uses outcomes only after ranking and is an oracle, not obtainable performance. See evidence/heldout.json and evidence/decisions.json.gz. The intervention was chosen after inspecting these development data.

evidence/selection_check.json records separate Linux proposal checks, forcing the archived residual observations after each probe. These are not online trajectories. At calls 33 and 64 the local starts matched but the selected designs differed. The shared cold call at 9 had no profile. No new physics results were obtained. Unit tests run from repository root with python -B -m unittest experiments.x57_branch_boundary.test_policy.
