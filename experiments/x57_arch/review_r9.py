"""Matched 2x2 objective/decision replay. No simulation. Optional finite-pool sequential mode.

python -m experiments.x57_arch.review_r9 N16_FOLDER R5_PANEL_FOLDER [--arm RA-LSBO]
The N16 histories are reconstructed from the original full arm for all policies.
Use --sequential r9 or r10 --include-cold for six-seed matched archive races.
Use --compare-r10 for R9 vs R10 forecasts on other seeds' non-dual designs.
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


def cases(plan,rows,panel,*,include_cold=False):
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
            if include_cold and n==8:
                yield n,seed,history,best,pool
            elif best is not None and sum(r["score"] is not None for r in history)>=3:
                yield n,seed,history,best,pool


def step(state,designs):
    """Intercept only candidate generation. Keep the model state and calibration."""
    class Ranked(Exception):
        pass

    engine=state.engine
    optimizer=engine.optimizer
    policy=optimizer.risk_policy
    refinement=policy.refinement
    record=policy.record

    @torch.no_grad()
    def cold(stage,pool,scores,features,normalized,head,names,models,*args,**kwargs):
        from ra_lsbo.x57_energy_surrogate import engineering_log_probability
        if stage!="cold_raw":
            raise RuntimeError("Expected the first cold ranking")
        x=optimizer.representation.features(designs)
        score=engineering_log_probability(x,head,names,models,head.bounds)
        if not policy.completion_off:
            score=score+torch.from_numpy(policy.reach.log_probabilities(designs)).reshape_as(score)
        if not torch.isfinite(score).all():
            raise ValueError("Invalid cold ranking")
        i=max(range(len(designs)),key=lambda j:(score[j].item(),optimizer.space.key(designs[j])))
        log=head.record(x[i:i+1])
        if not policy.completion_off:
            log["reach_base"]=policy.reach.raw([designs[i]]).item()
        raise Ranked(i,log,score[i].exp().item())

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
    policy.record=cold
    try:
        state.ask()
    except Ranked as selected:
        return selected.args
    finally:
        policy.refinement=refinement
        policy.record=record
    raise RuntimeError("Expected a finite-pool ranking")


def sequential(p,plan,rows,panel,arm,*,include_cold=False,until=16,seeds=None):
    """N9..16 by default, conditional on warm starts. No continuous proposals.

    Only non-dual autonomous designs from other seeds can enter training.
    Never feed back a diagnostic label, another policy's forecast or an unselected row.
    """
    name="bounded" if getattr(p,"r9",False) else "classic"
    for n,seed,h,best,targets in cases(plan,rows,panel,include_cold=include_cold):
        if n!=8 or (seeds is not None and seed not in seeds):
            continue
        pool=[r for r in targets if not r.get("diagnostic_only") and r["seed"]!=seed]
        with TemporaryDirectory() as tmp:
            with redirect_stdout(sys.stderr):
                state=policies.policy(p,arm,seed,h,Path(tmp)/"sequence")
            for pos in range(9,until+1):
                designs=[p.candidate_class(**r["candidate"]) for r in pool]
                warm=best is not None and sum(r["score"] is not None for r in state.engine.history)>=3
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
                    best=row["score"] if best is None else max(best,row["score"])
                yield dict(seed=seed,arm=arm,mode=name,n=pos,id=row["candidate_id"],
                           best=best,gain=None if old is None else best-old,feasible=row["feedback"]["usable"],
                           warm=warm,calibrated=getattr(p,"r10",False),
                           predicted_pass=probability,energy_experts=log)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("panel",type=Path)
    parser.add_argument("--arm",choices=policies.ARMS)
    parser.add_argument("--seed",type=int,help="One archived seed for the matched forecast")
    parser.add_argument("--history",type=int,choices=(8,16),help="Limit the matched forecast to one prefix")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-r10",action="store_true",help="Compare R9 and R10 in the strict archive pool")
    mode.add_argument("--sequential",choices=("r8","r9","r10"),help="Reveal only selected archived outcomes")
    parser.add_argument("--include-cold",action="store_true",help="Also replay seeds without an initial warm GP")
    parser.add_argument("--until",type=int,choices=range(9,65),metavar="9..64")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan,rows=archived(args.archive)
    if args.seed is not None and args.seed not in plan["seeds"]:
        parser.error("Seed missing from the archive")
    if not args.sequential and (args.include_cold or args.until):
        parser.error("Use --include-cold and --until with --sequential")
    problems=[]
    versions=["r9","r10"] if args.compare_r10 else ["r8","r9"]
    for version in ([args.sequential] if args.sequential else versions):
        p=domain.Problem(FROZEN,"unused",revision=domain.R3)
        r4.enable(p,boundary=True,r9=version=="r9",r10=version=="r10")
        hardware.enable_motor_screen(p)
        problems.append(p)
    if args.sequential:
        if args.history:
            parser.error("Use --history only for matched forecasts")
        for arm in ([args.arm] if args.arm else policies.ARMS):
            for step in sequential(problems[0],plan,rows,args.panel,arm,include_cold=args.include_cold,
                                   until=args.until or 16,seeds=None if args.seed is None else [args.seed]):
                print(json.dumps(step,allow_nan=False),flush=True)
        return
    for n,seed,h,best,pool in cases(plan,rows,args.panel):
        if (args.history and n!=args.history) or (args.seed is not None and seed!=args.seed):
            continue
        if args.compare_r10:
            pool=[r for r in pool if not r.get("diagnostic_only") and r["seed"]!=seed]
        candidates=[p.candidate_class(**t["candidate"]) for t in pool]
        for arm in ([args.arm] if args.arm else policies.ARMS):
            old,new=[forecast(problem,seed,arm,h,candidates) for problem in problems]
            same=(("mean","sd","log_gain","log_ei","resource") if args.compare_r10
                  else ("weight","raw_pass","resource","engineering","stall_pass"))
            for key in same:
                torch.testing.assert_close(old[key],new[key],rtol=1.e-8,atol=1.e-9)
            for i,t in enumerate(pool):
                f=t["feedback"]
                actual=t["kg_per_kWh"]*(1.+r4.credit(t)) if f["usable"] else None
                row=dict(n=n,seed=seed,arm=arm,id=t["candidate_id"],stall=f["constraints"].get("stall_speed"),
                         best=best,utility=actual,gain=max(0.,actual-best) if actual is not None else 0.)
                if args.compare_r10:
                    row.update(versions=versions,margins={k:f["constraints"].get(k) for k in r4_policy.MARGINS})
                for name,pred in (("old",old),("new",new)):
                    row[name]={k:v[i].item() for k,v in pred.items()}
                print(json.dumps(row,allow_nan=False))


if __name__=="__main__":
    main()
