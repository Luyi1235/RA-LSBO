"""Read-only replay of P0.12 and its P0.9 controls. No optimizer or solver."""
from collections import Counter
import json
from statistics import mean

import numpy as np

from experiments.x57_case_c_payload.prepare import FROZEN
from . import refinement, run
from .domain import LAYOUTS


def review():
    p = run.Problem(FROZEN, "unused")
    base, rows, tables, report = refinement.replay(p, run.core.HOME)
    dual = tables["matrix.csv"]
    pairs = [v for v in tables["pairs.csv"] if v["delta_stored_Wh"] is not None]
    blocks = [[base[k, f] for f in LAYOUTS] for k in range(1, 73)]
    ranks = {}
    for load in (41., 55., 61.5):
        full = [[v["stored_Wh"] for v in group] for group in blocks
                if group[0]["payload_kg"] == load and all(v["stored_Wh"] is not None for v in group)]
        a = np.array(full)
        refinement.require(all(len(set(col)) == len(a) for col in a.T), "Ties require average ranks")
        rho = np.corrcoef(a.argsort(axis=0).argsort(axis=0).T)
        ranks[load] = dict(triplets=len(a), dep_dual=float(rho[1,2]), tip_dual=float(rho[0,2]))
    wins = {}
    for rule in ("official_usable", "common_screen", "screened"):
        counts = Counter()
        for group in blocks:
            best = max((v for v in group if v[rule]), key=lambda v: v["kg_per_kWh"], default=None)
            counts[best["layout"] if best else "none"] += 1
        wins[rule] = dict(counts)
    return dict(coverage_before=report["coverage_before"], coverage_after=report["coverage_after"],
                calls=len(rows), outcomes=dict(Counter(v["outcome"] for v in dual)), wins=wins,
                complete_pairs=len(pairs), saving_Wh=-mean(v["delta_stored_Wh"] for v in pairs),
                saving_pct=-100*mean(v["delta_stored_Wh"]/v["old_stored_Wh"] for v in pairs),
                delta_margin_mps=mean(v["delta_margin_mps"] for v in pairs),
                recovered=[v["block"] for v in tables["pairs.csv"] if v["screened"] and not v["old_screened"]],
                current_only_margins={v["block"]: v["margin_mps"] for v in dual
                                      if v["screened"] and not v["official_usable"]},
                max_load=max(v["max_aux_load_fraction"] or 0 for v in dual), energy_ranks=ranks)


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
