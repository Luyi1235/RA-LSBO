"""Matched, read-only N8 forecasts on untrained historical designs.

Usage: python -m experiments.x57_arch.review_r8 N16_FOLDER R5_PANEL_FOLDER
The histories are R3 starts. R3 autonomous duals are excluded because their
drag scenario changed. The R5 panel is used strictly for offline scoring.
Rows from different seeds are repeated forecasts, not independent flights.
"""
import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.risk_core.completion_refinement import RiskWeightedRefinement
from . import domain, hardware, policies, r4, r4_policy
from .review_r4 import archived

PANEL = "b5f6f199bf8d4f8925f735501ac6a62376ba235536d0d1cc38cf25318a3712bb"


def split(rows, folder):
    data = (folder/"calls.jsonl.gz").read_bytes()
    if hashlib.sha256(data).hexdigest() != PANEL:
        raise ValueError("Expected the R5 paired diagnostic archive")
    initial = [r for r in rows if r["arm"] == "shared"]
    seen = {r["candidate_id"] for r in initial}
    targets = [r for r in rows if r["arm"] != "shared" and
               r["candidate"]["discrete"]["prop_layout"] != domain.DUAL]
    panel = list(map(json.loads, gzip.decompress(data).splitlines()))
    targets.extend(r for r in panel if r["candidate_id"] not in seen)
    keys = {r["candidate_id"] for r in targets}
    if len(seen)!=48 or keys & seen or len(keys)!=len(targets) or not all(r["diagnostic_only"] for r in panel):
        raise ValueError("Invalid holdout separation")
    return initial, targets


def forecast(p, seed, arm, history, candidates):
    """Stop after fitting the production models. Never call tell() on a target."""
    class Fitted(Exception):
        pass

    with TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        state = policies.policy(p,arm,seed,history,Path(tmp)/"forecast")
        optimizer = state.engine.optimizer
        result = {}

        @torch.no_grad()
        def capture(native, completion):
            x = optimizer.representation.features(candidates).unsqueeze(-2)
            raw = native.native
            ei = raw.improvement((x-raw.offset)/raw.scale).reshape(-1)
            resource = native.energy.log_probability(x) + completion.log_probability(x).clamp_min(
                r4_policy.LOG_MIN_COMPLETION)
            result["log_ei"] = ei.tolist()
            result["resource"] = resource.reshape(-1).exp().tolist()
            for mode, cls in (("r5",RiskWeightedRefinement), ("r7",r4_policy.BalancedRefinement),
                              ("r8",r4_policy.BoundaryRefinement)):
                score = cls(native,completion).log_acquisition(x).reshape(-1)
                result[mode] = score.tolist()
                if mode == "r5":
                    result["raw_pass"] = (score-ei).exp().tolist()
            raise Fitted()

        optimizer.risk_policy.refinement = capture
        try:
            state.ask()
        except Fitted:
            return result
        raise RuntimeError("Expected the performance-stage surrogate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("panel",type=Path)
    parser.add_argument("--arm",choices=policies.ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan,rows = archived(args.archive)
    initial,targets = split(rows,args.panel)
    p = domain.Problem(FROZEN,"unused",revision=domain.R3)
    r4.enable(p,boundary=True)
    hardware.enable_motor_screen(p)
    candidates = [p.candidate_class(**t["candidate"]) for t in targets]
    for seed in plan["seeds"]:
        history = sorted((r4.objective(r) for r in initial if r["seed"]==seed),key=lambda r:r["evaluation"])
        best = max((r["score"] for r in history if r["feedback"]["usable"]),default=None)
        if best is None or sum(r["score"] is not None for r in history)<3:
            continue
        for arm in ([args.arm] if args.arm else policies.ARMS):
            predictions = forecast(p,seed,arm,history,candidates)
            for i,t in enumerate(targets):
                f = t["feedback"]
                actual = t["kg_per_kWh"]*(1.+r4.credit(t)) if f["usable"] else None
                entry = dict(seed=seed,arm=arm,id=t["candidate_id"],stall=f["constraints"].get("stall_speed"),
                             outcome=f["outcome"],utility=actual,best=best,
                             gain=max(0.,actual-best) if actual is not None else 0.,
                             **{k:v[i] for k,v in predictions.items()})
                if not math.isfinite(entry["raw_pass"]) or not 0.<=entry["raw_pass"]<=1.+1.e-8:
                    raise ValueError("Invalid raw feasibility")
                print(json.dumps(entry,allow_nan=False))


if __name__ == "__main__":
    main()
