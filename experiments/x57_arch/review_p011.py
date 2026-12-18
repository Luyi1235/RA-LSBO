"""Reproduce the P0.11 evidence without starting the solver or an optimizer."""
from pathlib import Path
import json
from statistics import mean, median

import numpy as np
from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.budget import digest
from . import exposure, recheck, run
from .domain import TIP, DEP, DUAL
from .review_p09 import read_archive, compare_tables, require

SOURCE = "8a938c1773183c8ba2be386555114147265ea507"
CODE = "755cbb66ad6fcaae6f1bd85d79af384e55c09d26"
MANIFEST = "8bc4d001474bccea481c072066d35b0e2f2e309a472f3f1c7d26905d4b5f763f"


def review(root):
    files, rows, plan, report = read_archive(48, root, "x57-arch-b-combined-755cbb66ad-n48",
                                             SOURCE, MANIFEST)
    p = run.Problem(FROZEN, "unused")
    expected = run.plan_for(p, CODE, "combined", 12)
    require(all(digest(expected[k]) == digest(plan[k]) for k in (
        "code", "stage", "slots", "blocks", "chosen", "config", "rosters", "exposure")), "Wrong panel")
    control = exposure.controls(plan, p, run.core.HOME)
    result, tables = exposure.summarize(plan, p, control, rows)
    require(all(v == report[k] for k, v in result.items()), "Report mismatch")
    compare_tables(files, {**tables, **recheck.diagnostics(rows)})
    paired = [r for r in tables["pairs.csv"] if r["delta_stored_Wh"] is not None]
    best = {(r["block"], r["layout"]): r["best_eta"] for r in tables["competition.csv"]
            if r["period"] == "P0.11" and r["best_eta"] is not None}
    diff = [100*(best[k, DUAL]/best[k, TIP]-1) for k in range(73, 89)
            if (k, DUAL) in best and (k, TIP) in best]
    # All completed nominal missions, including constraint violations. Only compare
    # rankings at fixed payload. Neither these ranks nor the outcomes enter BO.
    cells = [v for v in control[0] if v["layout"] != DUAL] + tables["matrix.csv"]
    nominal = {(v["block"], v["layout"]): v for v in cells if v["variant"] == "ref"}
    ranks = {}
    for payload in (55., 61.5):
        triple = [[nominal[k, f]["stored_Wh"] for f in (TIP, DEP, DUAL)]
                  for k in range(73, 89) if nominal[k, TIP]["payload_kg"] == payload]
        values = np.array([v for v in triple if None not in v])
        require(all(len(set(v)) == len(values) for v in values.T), "Tied energies need average ranks")
        rho = np.corrcoef(values.argsort(axis=0).argsort(axis=0).T)
        ranks[payload] = dict(n=len(values), dep_dual=float(rho[1, 2]), tip_dual=float(rho[0, 2]))
    return dict(before=report["dual_before"], after=report["dual_after"],
                mean_delta_Wh=result["mean_delta_Wh"], pairs=len(paired),
                mean_saving_pct=mean(-100*r["delta_stored_Wh"]/r["old_stored_Wh"] for r in paired),
                mean_delta_margin_mps=mean(r["delta_margin_mps"] for r in paired),
                both=len(diff), dual_beats_tip=sum(x > 0 for x in diff),
                dual_vs_tip_median_pct=median(diff), energy_ranks=ranks)


if __name__ == "__main__":
    print(json.dumps(review(Path("results")), indent=2))
