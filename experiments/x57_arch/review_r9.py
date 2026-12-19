"""Matched 2x2 objective/decision replay. No simulation. Optional finite-pool sequential mode.

python -m experiments.x57_arch.review_r9 N16_FOLDER R5_PANEL_FOLDER [--arm RA-LSBO]
The N16 histories are reconstructed from the original full arm for all policies.
All original starts are historical. Neither replay represents an online R5 run.
"""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.risk_core.completion_refinement import RiskWeightedRefinement
from ra_lsbo.risk_core.objective import log_improvement
from . import domain, hardware, policies, r4, r4_policy
from .review_r4 import archived
from .review_r8 import split


def forecast(p, seed, arm, history, candidates):
    """Capture one production fit. Score both objective rules on identical features."""
    class Fitted(Exception):
        pass

    with TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        state=policies.policy(p,arm,seed,history[:8],Path(tmp)/"forecast")
        # Rebuild with the same eight-point initial schedule for every prefix.
        for row in history[8:]:
            state.engine.online.append(state.engine._accept(row,row["phase"]))
        state.pos=len(history)
        optimizer=state.engine.optimizer
        result={}

        @torch.no_grad()
        def capture(native,completion):
            raw=native.native
            x=optimizer.representation.features(candidates).unsqueeze(-2)
            nx=(x-raw.offset)/raw.scale
            post=raw.model.posterior(nx)
            ei=raw.improvement(nx)
            gain=log_improvement(raw,nx)
            raw_pass=RiskWeightedRefinement(native,completion).log_acquisition(x)-ei
            resource=(native.energy.log_probability(x)+completion.log_probability(x).clamp_min(
                      r4_policy.LOG_MIN_COMPLETION)).flatten()
            stall=torch.full_like(ei,.5)
            if r4_policy.STALL in raw.constraints:
                model,limit=raw.constraints[r4_policy.STALL]
                margin=model.posterior(nx)
                stall=torch.special.ndtr((limit-margin.mean)/margin.variance.clamp_min(1.e-12).sqrt())
            classic=r4_policy.BoundaryRefinement(native,completion).log_acquisition(x)
            bounded=r4_policy.StandardizedRefinement(native,completion).log_acquisition(x)
            torch.testing.assert_close(classic-ei,bounded-gain,rtol=1.e-9,atol=1.e-8)
            result.update(mean=post.mean*raw.std+raw.mean,sd=post.variance.sqrt()*raw.std,
                          prior=raw.model.mean_module(nx)*raw.std+raw.mean,
                          log_ei=ei,log_gain=gain,raw_pass=raw_pass.exp(),weight=(classic-ei).exp(),
                          resource=resource.exp(),engineering=(raw_pass-resource).exp(),stall_pass=stall,
                          classic=classic,bounded=bounded)
            raise Fitted()

        optimizer.risk_policy.refinement=capture
        try:
            state.ask()
        except Fitted:
            return {k:v.flatten() for k,v in result.items()}
        raise RuntimeError("Expected a warm acquisition")


def cases(plan,rows,panel):
    initial,targets=split(rows,panel)
    for n in (8,16):
        for seed in plan["seeds"]:
            seq=[r for r in initial if r["seed"]==seed]
            pool=targets
            if n==16:
                extra=[r for r in rows if r["seed"]==seed and r["arm"]==policies.ARMS[0]]
                if any(r["candidate"]["discrete"]["prop_layout"]==domain.DUAL for r in extra):
                    continue  # autonomous dual observations predate the R5 drag change
                seq=seq+extra
                pool=[r for r in targets if r["seed"]!=seed]
            history=sorted((r4.objective(r) for r in seq),key=lambda r:r["evaluation"])
            if ([r["evaluation"] for r in history]!=list(range(1,n+1)) or
                    {t["candidate_id"] for t in pool}.intersection(r["candidate_id"] for r in history)):
                raise ValueError("Incomplete history or leaked candidate")
            best=max((r["score"] for r in history if r["feedback"]["usable"]),default=None)
            if best is not None and sum(r["score"] is not None for r in history)>=3:
                yield n,seed,history,best,pool


def step(state,designs):
    """Intercept only candidate generation. Keep the model state and calibration."""
    class Ranked(Exception):
        pass

    engine=state.engine
    optimizer=engine.optimizer
    policy=optimizer.risk_policy
    refinement=policy.refinement

    @torch.no_grad()
    def capture(native,completion):
        x=optimizer.representation.features(designs).unsqueeze(-2)
        score=refinement(native,completion).log_acquisition(x).flatten()
        if not torch.isfinite(score).all():
            raise ValueError("Invalid ranking")
        i=int(score.argmax())
        xi=x[i]
        log=engine.energy.record(xi)
        if not policy.completion_off and policy.reach is not None:
            log["reach_base"]=policy.reach.raw([designs[i]]).item()
        raw=native.native
        ei=raw.improvement((xi-raw.offset)/raw.scale)
        lp=RiskWeightedRefinement(native,completion).log_acquisition(xi)-ei
        raise Ranked(i,log,lp.exp().item())

    policy.refinement=capture
    try:
        state.ask()
    except Ranked as selected:
        return selected.args
    finally:
        policy.refinement=refinement
    raise RuntimeError("Expected a warm ranking")


def sequential(p,plan,rows,panel,arm):
    """N9..16 conditional on warm starts. No continuous proposals.

    Only non-dual autonomous designs from other seeds can enter training.
    Never feed back a diagnostic label, another policy's forecast or an unselected row.
    """
    name="bounded" if getattr(p,"r9",False) else "classic"
    for n,seed,h,best,targets in cases(plan,rows,panel):
        if n!=8:
            continue
        pool=[r for r in targets if not r.get("diagnostic_only") and r["seed"]!=seed]
        with TemporaryDirectory() as tmp:
            with redirect_stdout(sys.stderr):
                state=policies.policy(p,arm,seed,h,Path(tmp)/"sequence")
            for pos in range(9,17):
                designs=[p.candidate_class(**r["candidate"]) for r in pool]
                with redirect_stdout(sys.stderr):
                    i,log,probability=step(state,designs)
                picked=pool.pop(i)
                if (picked["candidate_id"] in {r["candidate_id"] for r in state.engine.history} or
                        picked["candidate"]["discrete"]["prop_layout"]==domain.DUAL):
                    raise ValueError("Incompatible replay observation")
                row=r4.objective(dict(picked,seed=seed,arm=arm,evaluation=pos,online=pos-8,
                                      phase=state.engine.optimizer.search_phase(),proposal=dict(energy_experts=log)))
                with redirect_stdout(sys.stderr):
                    state.engine.online.append(state.engine._accept(row,row["phase"]))
                old=best
                if row["feedback"]["usable"]:
                    best=max(best,row["score"])
                yield dict(seed=seed,arm=arm,mode=name,n=pos,id=row["candidate_id"],
                           best=best,gain=best-old,feasible=row["feedback"]["usable"],
                           predicted_pass=probability,energy_experts=log)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("panel",type=Path)
    parser.add_argument("--arm",choices=policies.ARMS)
    parser.add_argument("--seed",type=int,help="One archived seed for the matched forecast")
    parser.add_argument("--history",type=int,choices=(8,16),help="Limit the matched forecast to one prefix")
    parser.add_argument("--sequential",choices=("r8","r9"),help="Reveal only selected archived outcomes")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan,rows=archived(args.archive)
    problems=[]
    for new in (False,True):
        p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        r4.enable(p,boundary=True,r9=new)
        hardware.enable_motor_screen(p)
        problems.append(p)
    if args.sequential:
        if args.history or args.seed is not None:
            parser.error("Use --history and --seed only for matched forecasts")
        for arm in ([args.arm] if args.arm else policies.ARMS):
            for step in sequential(problems[int(args.sequential=="r9")],plan,rows,args.panel,arm):
                print(json.dumps(step,allow_nan=False),flush=True)
        return
    for n,seed,h,best,pool in cases(plan,rows,args.panel):
        if (args.history and n!=args.history) or (args.seed is not None and seed!=args.seed):
            continue
        candidates=[p.candidate_class(**t["candidate"]) for t in pool]
        for arm in ([args.arm] if args.arm else policies.ARMS):
            old,new=[forecast(problem,seed,arm,h,candidates) for problem in problems]
            for key in ("weight","raw_pass","resource","engineering","stall_pass"):
                torch.testing.assert_close(old[key],new[key],rtol=1.e-8,atol=1.e-9)
            for i,t in enumerate(pool):
                f=t["feedback"]
                actual=t["kg_per_kWh"]*(1.+r4.credit(t)) if f["usable"] else None
                row=dict(n=n,seed=seed,arm=arm,id=t["candidate_id"],stall=f["constraints"].get("stall_speed"),
                         best=best,utility=actual,gain=max(0.,actual-best) if actual is not None else 0.)
                for name,pred in (("old",old),("new",new)):
                    row[name]={k:v[i].item() for k,v in pred.items()}
                print(json.dumps(row,allow_nan=False))


if __name__=="__main__":
    main()
