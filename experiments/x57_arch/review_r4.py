"""Read-only validation from the original R3 N16 ledger. Never submit a new design."""
import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit, logit, ndtr
import torch

from ra_lsbo.partial_refinement.posterior import group_divisors
from ra_lsbo.x57_cold_risk import _kernel
from experiments.x57_case_c_payload.prepare import FROZEN
from . import domain, hardware, policies, r4
from .r4_policy import intercept, terminal_observation
from types import SimpleNamespace
from ra_lsbo.x57_residual import LIMIT
from experiments.x57_case_b_formal.cold_margin import BoundaryGP
from .review_r2 import features
from .review_r3 import forecast, FixedKernel

LEDGER="119f9b8b7c86268116f1a764fde2e14c23622d7ab068441eb6a7e3c69b0e5bef"


def archived(folder):
    data=(folder/"calls.jsonl.gz").read_bytes()
    if hashlib.sha256(data).hexdigest()!=LEDGER:
        raise ValueError("Expected de23d036b6 N16")
    rows=list(map(json.loads,gzip.decompress(data).splitlines()))
    plan=json.loads((folder/"plan.json").read_bytes())
    if tuple(plan["arms"])!=policies.ARMS or len({x["call_id"] for x in rows})!=240:
        raise ValueError("Wrong trajectories")
    return plan,rows


def histories(plan,rows):
    for seed in plan["seeds"]:
        for arm in policies.ARMS:
            seq=sorted((r for r in rows if r["seed"]==seed and r["arm"] in ("shared",arm)),
                       key=lambda x:x["evaluation"])
            if [r["evaluation"] for r in seq]!=list(range(1,17)):
                raise ValueError("Invalid history")
            yield seed,arm,seq


# Historical R4 diagnostic only. The live policy does not consume this transform.
class AreaMargin:
    """Fit V*sqrt(S). Recover the original sign against limit*sqrt(S) at the query."""
    def __init__(self,x,y,axis,area):
        self.axis=axis
        self.lo,self.hi=area
        u=(y+LIMIT)*self.root(x)
        self.mean=u.mean()
        # Singletons carry a location but no sample variance.
        spread=LIMIT*(math.sqrt(self.hi)-math.sqrt(self.lo))/math.sqrt(12.)
        self.sd=(u.std() if len(u)>1 else u.new_tensor(spread)).clamp_min(1.e-6)
        self.model=BoundaryGP(x,(u-self.mean)/self.sd)
        # BoundaryGP's RMS scaling is intended for zero-centered physical margins.
        # Undo it for the standardized residual and its variance consistently.
        self.factor=self.model.scale

    def root(self,x):
        return (self.lo+(self.hi-self.lo)*x[...,self.axis]).clamp_min(1.e-12).sqrt()

    def posterior(self,x):
        post=self.model.posterior(x)
        threshold=(LIMIT*self.root(x)-self.mean)/self.sd
        return SimpleNamespace(mean=post.mean*self.factor-threshold.unsqueeze(-1),variance=post.variance)


def score(plan,rows):
    # Matched, fixed-kernel forecasts using only preceding data. The ledger
    # does not store VAE states, so these are surrogate diagnostics only.
    variables=plan["variables"]
    j=next(i for i,v in enumerate(v for v in variables if v["kind"]=="continuous") if v["name"]=="wing_area")
    area=next(v["bounds"] for v in variables if v["name"]=="wing_area")
    loss=[]
    stall=[]
    terminal=[]
    effects=[]
    for _,_,seq in histories(plan,rows):
        log_odds=0.
        ids={}
        inputs=torch.tensor([features(t,variables,ids) for t in seq],dtype=torch.double)
        x=inputs[:,:-3]
        n=x.shape[1]//2
        divisor=x.new_tensor(.5*group_divisors(2*n+4,n,.4,1.5)[:2*n])
        matrix=_kernel(inputs,inputs,divisor).numpy()
        e,r,exact,exact_finished=[],[],[],[]
        g=[r["feedback"]["constraints"].get("stall_speed") for r in seq]
        for i,p in enumerate(forecast(seq,variables),8):
            target,partial,complete=p[4],p[6],p[7]
            weight=1./(1.+math.exp(-log_odds))
            m=weight*partial+(1.-weight)*complete
            observations=[terminal_observation(t) for t in seq[:i]]
            pred=FixedKernel(matrix,observations,0.,1.).predict([[i]])
            b=ndtr(-pred["mean"][0]/math.sqrt(pred["variance"][0]))
            pe=expit(logit(m)+intercept(e))
            pr=expit(logit(b)+intercept(r))
            projected=min(pe,.5*(pe+pr))
            ce=expit(logit(complete)+intercept(exact))
            ce_finished=expit(logit(complete)+intercept(exact_finished))
            probs=np.array([partial,complete,m,m*b,min(m,b),pe,projected,
                            min(ce,(ce+pr)/2.),min(ce_finished,(ce_finished+pr)/2.),
                            (partial+complete)/2.,min(complete,(complete+b)/2.)])
            effects.append((pe>pr,pe-projected,weight))
            reached=float(seq[i]["feedback"]["completion"] is True)
            terminal.append((np.array([b,pr,max(projected,pr)])-reached)**2)
            r.append((b,reached))
            e.append((m,target))
            exact.append((complete,target))
            if reached:
                exact_finished.append((complete,target))
            errors=(probs-target)**2
            log_odds+=errors[1]-errors[0]
            loss.append(errors)
            if g[i] is None:
                continue
            ix=[k for k in range(i) if g[k] is not None]
            model=AreaMargin(x[ix],x.new_tensor([g[k] for k in ix]),j,area)
            post=model.posterior(x[i:i+1])
            scaled=float(torch.special.ndtr(-post.mean/post.variance.sqrt()).item())
            trace=seq[i]["proposal"]["risk_audit"]
            chosen=trace.get("cold") or trace["final"]
            original=math.exp(chosen["effects"]["stall_speed"]["log_value"])
            stall.append((g[i]<=0,original,scaled))
    u=np.array(stall)
    binding,change,weight=np.asarray(effects).T
    return dict(queries=len(loss),reach_binding=int(binding.sum()),mean_reduction=float(change.mean()),
                partial_weight_mean=float(weight.mean()),energy_brier=dict(zip(
                ["partial","exact","mixture","product","minimum","calibrated_energy","ordered",
                 "A1_ordered","A1_no_stop_in_energy_calibration","A3_fixed_half_no_calibration",
                 "A1_no_calibration"],
                np.mean(loss,axis=0).tolist())),reach_brier_base_calibrated_ordered=np.mean(terminal,axis=0).tolist(),
                stall_labels=len(u),stall_brier_logged_scaled=((u[:,1:]-u[:,:1])**2).mean(axis=0).tolist(),
                stall_correct_logged_scaled=((u[:,1:]>=.5)==u[:,:1]).sum(axis=0).tolist())


def paired_proposals(plan,rows,mode):
    """Reset RNG and rebuild the optimizer for every trial. Stop before evaluation."""
    p=domain.Problem(FROZEN,"unused",revision=domain.R3)
    hardware.enable_motor_screen(p)
    if mode=="r5":
        r4.enable(p)
    for seed,arm,seq in histories(plan,rows):
        for trend in ([True,False] if mode=="prior" else [False]):
            init=[r4.objective(t) for t in seq[:8]] if mode=="r5" else seq[:8]
            with TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
                state=policies.policy(p,arm,seed,init,Path(tmp)/"replay")
                state.engine.optimizer.transport_prior=trend
                pick=state.ask()
                t=p.request(pick,"read-only",seed,arm,9)
                q=pick["proposal"]
                if mode=="r5":
                    pred=q["prediction"]
                    pe,pr=pred["p_usable_energy"],pred["p_complete"]
                    if not math.isclose(pe*pred["reach_factor"],pred["p_energy_projected"],
                                        abs_tol=1.e-7):
                        raise ValueError("Reach correction mismatch")
            yield dict(seed=seed,arm=arm,analytic_trend=trend,stage=q["risk_stage"],
                       layout=t["point"]["discrete"]["prop_layout"],payload=t["payload_kg"],
                       area=t["point"]["continuous"]["wing_area"],candidate_id=t["candidate_id"],
                       original_id_match=t["candidate_id"]==seq[8]["candidate_id"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--mode",choices=("score","prior","r5"),default="score")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan,rows=archived(args.folder)
    if args.mode=="score":
        print(json.dumps(score(plan,rows),allow_nan=False))
    else:
        for result in paired_proposals(plan,rows,args.mode):
            print(json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
