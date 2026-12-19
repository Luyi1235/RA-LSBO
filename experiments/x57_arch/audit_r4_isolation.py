"""Read-only N8 intervention tests. No worker, synthetic evaluation, or optimizer write-back."""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.budget import digest
from ra_lsbo.x57_energy_stop import STATUS, verified_stop
from . import domain, hardware, policies, r4, r4_policy as rp
from .review_r4 import archived, histories


def exchange_prefixes(history):
    """Rotate verified truncated histories while keeping the binary dispatch observations fixed."""
    rows=deepcopy(history)
    cuts=[r for r in rows if r["feedback"]["outcome"]==STATUS]
    if len(cuts)<2 or not all(verified_stop(r["worker_result"]) for r in cuts):
        raise ValueError("Need at least two verified cuts to test the mask")
    responses=[r["worker_result"] for r in cuts]
    for row,other in zip(cuts,responses[1:]+responses[:1]):
        row["worker_result"]=other
    return rows


def block_check(engine):
    """For A2 compare posteriors on fixed physical points with and without all other branches."""
    rep=engine.optimizer.representation
    arm=policies.ARMS[2]
    points=[o.candidate for o in engine.optimizer.observations]
    policy=engine.optimizer.risk_policy
    keys=[rep.space.branch_key(c.discrete) for c in points]
    worst=np.zeros(4)
    def vector(head,reach,x,cs):
        return torch.stack([head.log_probability(x).exp(),head.forecast(x)[1].exp(),
                            reach.log_probability(x).exp(),reach.raw(cs)],dim=-1)
    with torch.no_grad():
        for key in dict.fromkeys(keys):
            idx=[i for i,k in enumerate(keys) if k==key]
            cs=[points[i] for i in idx]
            rows=[engine.history[i] for i in idx]
            head=rp.Energy(rep,cs,rows,engine.seed,engine.energy.bounds,arm)
            obs=[rp.terminal_observation(r) for r in rows]
            reach=rp.Reach(rep,cs,obs,engine.seed,branch_only=True)
            reach.bind_energy(head)
            x=rep.features(cs)
            diff=vector(engine.energy,policy.reach,x,cs)-vector(head,reach,x,cs)
            worst=np.maximum(worst,diff.abs().amax(0).numpy())
    if worst.max()>1.e-6:
        raise AssertionError(("Cross-branch discrepancy",worst))
    return worst.tolist()


def preview(p,arm,seed,init):
    """Inspect the actual final candidate set, including the locally optimized points."""
    with TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        engine=policies.policy(p,arm,seed,init,Path(tmp)/"trial").engine
        policy=engine.optimizer.risk_policy
        original=policy.record
        out={}
        @torch.no_grad()
        def inspect(stage,candidates,scores,x,normalized,energy,names,models,terms,branches=None,**kwargs):
            original(stage,candidates,scores,x,normalized,energy,names,models,terms,branches,**kwargs)
            if stage not in ("cold","final"):
                return
            ids=[p.space.key(c) for c in candidates]
            i=ids.index(policy.audit[stage]["winner"])
            a=np.asarray(scores).reshape(-1)
            def arr(name):
                return np.asarray(terms[name]).reshape(-1)
            def flip(s):
                return bool(np.max(s)-s[i]>1.e-9)
            nuisance=sum(arr(k) for k in rp.MARGINS if k!=rp.STALL)
            reach=arr("completion")
            if "boundary" in policy.audit[stage]["effects"]:
                nuisance += arr("engineering_bonus")
                stall = models.get(rp.STALL)
                if stall:
                    known = stall[0].posterior(normalized).supported.reshape(-1).numpy()
                    nuisance -= rp.log_bonus(np.where(known, arr(rp.STALL), 0.))
                # Use the scoring backend for the exact zero check in A3.
                base = torch.where(energy.supported(x),terms["usable_energy"],0.)
                delta = terms["resource_bonus"] - rp.log_bonus(base)
                reach = reach + delta.reshape(-1).numpy()
            out.update(n=len(ids),four_factor=float(np.exp(nuisance[i])),
                       four_flip=flip(a-nuisance),completion_flip=flip(a-reach),
                       completion_binding=int((reach < -1.e-9).sum()),
                       completion_winner_factor=float(np.exp(reach[i])))
            if arm==policies.ARMS[3] and (policy.reach is not None or np.any(arr("completion")) or np.any(reach)):
                raise AssertionError("A3 used completion")
            if arm==policies.ARMS[1] and energy.partial:
                raise AssertionError("A1 has a partial expert")
            if arm==policies.ARMS[0]:
                rep=engine.optimizer.representation
                points=[o.candidate for o in engine.optimizer.observations]
                masked=rp.Energy(rep,points,engine.history,seed,energy.bounds,policies.ARMS[1])
                raw=policy.reach.raw(candidates)
                alt=masked.joint(x,raw.reshape(x.shape[:-1]).log())[0].reshape(-1).numpy()
                remove=arr("usable_energy")+arr("completion")
                if "resource_bonus" in terms:
                    remove=remove+arr("resource_bonus")
                    alt=alt+rp.log_bonus(np.where(masked.supported(x).reshape(-1).numpy(),alt,0.))
                out["partial_flip"]=flip(a-remove+alt)
            out["pool_id"]=digest(ids)
        policy.record=inspect
        pick=engine.suggest(9)
        q=pick["proposal"]
        out.update(seed=seed,arm=arm,stage=q["risk_stage"],winner=engine.pending[0],
                   layout=pick["candidate"]["discrete"]["prop_layout"],
                   forecast=q["prediction"]["p_energy_projected"])
        if getattr(p,"r10",False):
            out["r10"]=r4.R10
        if getattr(p,"r9",False):
            out["r9"]=r4.R9
        if getattr(p,"boundary",False):
            out.update(boundary=r4.BOUNDARY, **r4.decision_fields(q,boundary=True))
        if getattr(p,"cbob",False):
            out.update(cbob=r4.CBOB, **r4.decision_fields(q,cbob=True))
        if arm==policies.ARMS[2]:
            out["max_abs_delta_energy_implied_factor_reach"]=block_check(engine)
        return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--seeds",type=int,nargs="+")
    parser.add_argument("--arms",choices=policies.ARMS,nargs="+")
    ranking=parser.add_mutually_exclusive_group()
    ranking.add_argument("--r10",action="store_true",help="Audit R10 with margin calibration")
    ranking.add_argument("--r9",action="store_true",help="Audit the R9 objective with R8 weights")
    ranking.add_argument("--boundary",action="store_true",help="Audit R8 on the same archive")
    ranking.add_argument("--cbob",action="store_true",help="Audit R7 rankings on the same archive")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan,rows=archived(args.archive)
    p=domain.Problem(FROZEN,"unused",revision=domain.R3)
    r4.enable(p,cbob=args.cbob,boundary=args.boundary,r9=args.r9,r10=args.r10)
    hardware.enable_motor_screen(p)
    for seed,arm,seq in histories(plan,rows):
        if (args.seeds and seed not in args.seeds) or (args.arms and arm not in args.arms):
            continue
        init=[r4.objective(t) for t in seq[:8]]
        result=preview(p,arm,seed,init)
        if arm in policies.ARMS[:2]:
            changed=preview(p,arm,seed,exchange_prefixes(init))
            result["exchange_changed_winner"]=changed["winner"]!=result["winner"]
            result["exchange_same_pool"]=changed["pool_id"]==result["pool_id"]
            result["exchange_prediction_delta"]=abs(result["forecast"]-changed["forecast"])
            if arm==policies.ARMS[1] and (changed["winner"]!=result["winner"] or
                    not result["exchange_same_pool"] or changed["forecast"]!=result["forecast"]):
                raise AssertionError("A1 changed under a prefix exchange")
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
