"""Finite-pool stress test, using archived designs only. No RCAIDE calls.

All arms use the same stationary objective GP and margin kernel regression.
No posterior from another trajectory is imported. This inexpensive test does
not restore the learned representation, continuous search, or new physics.
"""
import argparse
import gzip
import hashlib
import math
from pathlib import Path
import json
from unittest.mock import patch

import numpy as np
from scipy.special import log_ndtr, ndtr
import torch

from ra_lsbo.risk_core import mixed_gp, joint as coupling
from ra_lsbo.risk_core.cbob import log_weight
from ra_lsbo.risk_core.objective import fit_objective, log_gain
from ra_lsbo.risk_core.boundary import log_bonus
from ra_lsbo.risk_core.margin_calibration import loo_excess_variance
from .review_r4 import archived
from .review_r5 import (ARMS, EPS, N32, FixedKernel, MISSION_SEGMENTS, OutputObservation,
                        PrefixGP, calibration, features, fuse, group_divisors,
                        matrices, path, shifted, _kernel)


_original=mixed_gp._truncated_moments


def fast(a,b,stable_tail=False):
    # Analytic one-sided normal moments in the ordinary range only.
    t=b if a==-np.inf else -a
    if (a==-np.inf or b==np.inf) and abs(t)<6.:
        m=math.exp(-.5*t*t-.5*math.log(2*math.pi)-log_ndtr(t))
        return (-m if a==-np.inf else m),1.-m*(m+t)
    return _original(a,b,stable_tail)


@torch.no_grad()
def objective_utility(x, done, left, y, best):
    # No latent encoder in this cheap replay. Omit the three ordinal risk IDs.
    design=x[:,:-3]
    scale=max(y.std(ddof=1),1.e-8)
    z=x.new_tensor((y-y.mean())/scale)
    gp=fit_objective(design[done],z[:,None])
    post=gp.posterior(design[left])
    return log_gain(post.mean,post.variance.clamp_min(1.e-12).sqrt(),
                    (best-y.mean())/scale).exp().reshape(-1).numpy()


def signed_probability(data, done, left, group, kernel, warm, *, cbob=False, boundary=False, r10=False):
    """Fixed-kernel analogue of the separate online margin models."""
    from experiments.x57_case_b_sharing.adapter import MARGINS
    # The unobserved group and the inactive cold model each give P=1/2.
    log_p = np.zeros(len(left))
    fitted = np.zeros_like(log_p) if boundary and warm else None
    for key in np.unique(group[left]):
        at = np.flatnonzero(group[left] == key)
        same = [i for i in done if group[i] == key]
        for name in MARGINS:
            def value(i):
                return data[i]["feedback"]["constraints"].get(name)
            keep = [i for i in same if value(i) is not None and np.isfinite(value(i))]
            y = np.array([value(i) for i in keep])
            if not keep or (not warm and np.all(y <= 0.)):
                log_p[at] -= math.log(2.)
                continue
            center_zero = not warm or len(y) < 3
            center = 0. if center_zero else y.mean()
            scale = max(np.sqrt(np.mean(y*y)), 1.e-12) if center_zero else max(y.std(ddof=1), 1.e-6)
            cross = kernel[np.ix_(keep, left[at])]
            cov = kernel[np.ix_(keep, keep)] + 1.e-4*np.eye(len(keep))
            w = np.linalg.solve(cov, cross)
            mean = center + (y-center) @ w
            extra = 0.
            if r10 and not center_zero:
                extra = loo_excess_variance(torch.from_numpy(cov),torch.from_numpy((y-center)/scale)).item()
            sd = scale * np.sqrt(np.maximum(1.-(w*cross).sum(0), 1.e-12)+extra)
            z = -mean/sd
            term = log_weight(torch.from_numpy(z)).numpy() if warm and cbob else log_ndtr(z)
            log_p[at] += term
            if fitted is not None:
                fitted[at] += term
    return log_p if fitted is None else log_p + log_bonus(fitted)


def race(data,variables,seed,arm,*,coupled=False,trace=False,signed=False,
         rank_start=False,diverse=False,unresolved=False,cbob=False,boundary=False,r9=False,r10=False):
    r9=r9 or r10
    boundary=boundary or r9
    if cbob and boundary:
        raise ValueError("Incompatible acquisition functions")
    if cbob or boundary:
        if coupled or trace or rank_start or diverse or unresolved:
            raise ValueError("Use the original cold start and no joint correction")
        signed=True
    tags={}
    x=torch.tensor([features(r,variables,tags) for r in data],dtype=torch.double)
    d=(x.shape[1]-3)//2
    scales=x.new_tensor(.5*group_divisors(2*d+4,d,.4,1.5)[:2*d])
    joint,branch,k,_=matrices(data,variables)
    local=arm==2
    classifier=_kernel(x,x,scales,local).numpy()
    resource=x.new_tensor(k)
    def kernel(a,b):
        return resource[a[:,0,None].long(),b[:,0].long()]
    group=x[:,-1].numpy().astype(int) if local else np.zeros(len(x),dtype=int)
    visited=[j for j,r in enumerate(data) if r["seed"]==seed and r["arm"]=="shared"]
    assert len(visited)==8
    labels={}
    def observe(i):
        row=data[i]
        vals=path(row)
        ok=len(vals)==len(MISSION_SEGMENTS)
        other=ok and not row["feedback"].get("stall_quarantine") and all(
            g is not None and g<=0 for name,g in row["feedback"]["constraints"].items() if name!="usable_energy")
        feasible=ok and math.fsum(vals)<=1. and row["feedback"]["usable"]
        return (vals,ok,other,row["kg_per_kWh"] if ok else None,row["kg_per_kWh"] if feasible else 0.)
    for i in visited:
        labels[i]=observe(i)
    hist={}
    curve=[]
    events={}
    choices=[]
    mask_hist=[]
    while len(visited)<64:
        left=np.setdiff1d(np.arange(len(data)),visited)
        done=[i for i in visited if labels[i][1]]
        best=max(v[-1] for v in labels.values())
        utility=other=np.ones(len(left))
        warm=bool(best and len(done)>=3)
        if done:
            cross=joint[np.ix_(done,left)]
            w=np.linalg.solve(joint[np.ix_(done,done)]+.01*np.eye(len(done)),cross)
            risk=joint*branch if local else joint
            h=np.linalg.solve(risk[np.ix_(done,done)]+.01*np.eye(len(done)),risk[np.ix_(done,left)])
            other=np.clip(.5+(np.array([labels[i][2] for i in done],float)-.5)@h,.02,.98)
            if warm or (rank_start and len(done)>=3):
                y=np.array([labels[i][3] for i in done])
                gap=y.mean()+(y-y.mean())@w-best
                sd=max(.01,y.std())*np.sqrt(np.maximum(1.-(w*cross).sum(0),1.e-12))
                if warm and r9:
                    utility=objective_utility(x,done,left,y,best)
                elif warm:
                    utility=gap*ndtr(gap/sd)+sd*np.exp(-.5*(gap/sd)**2)/math.sqrt(2.*math.pi)
                else:
                    # No incumbent. Compare against every complete objective in this history.
                    utility=ndtr((gap[None,:]+best-y[:,None])/sd[None,:]).mean(axis=0)
        if unresolved and not warm:
            # Restrict the novelty term to incomplete measurements of terminal
            # constraints. Neither a cut nor a known violation is a missing label.
            missing=[i for i in done if any(v is None for v in data[i]["feedback"]["constraints"].values())]
            if missing:
                kx=joint[np.ix_(missing,left)]*(group[missing,None]==group[left])
                utility=utility*np.sqrt(np.maximum(1.-kx.max(axis=0)**2,1.e-12))
        if diverse and not warm:
            # Same design-only coverage term in all arms. No hypothetical labels.
            kx=joint[np.ix_(visited,left)]
            weights=np.linalg.solve(joint[np.ix_(visited,visited)]+1.e-4*np.eye(len(visited)),kx)
            utility=utility*np.sqrt(np.maximum(1.-(kx*weights).sum(axis=0),1.e-12))
        if signed:
            margin=signed_probability(data,done,left,group,joint,warm,cbob=cbob,boundary=boundary,r10=r10)
            other=np.exp(margin)
        pr=None
        if arm!=3:
            ix=np.r_[visited,left]
            obs=[OutputObservation("interval",str(i),upper=0.,upper_inclusive=False) if labels[i][1] else
                 OutputObservation("interval",str(i),lower=0.) for i in visited]
            pred=FixedKernel(classifier[np.ix_(ix,ix)],obs,0.,1.).predict(np.arange(len(visited),len(x))[:,None])
            pr=np.clip(ndtr(-pred["mean"]/np.sqrt(pred["variance"])),EPS,1.-EPS)
        table=np.zeros((len(left),3))
        log_q=margin.copy() if signed else np.log(other)
        direct=np.empty_like(other)
        support=np.zeros(len(left),dtype=bool) if boundary and warm else None
        theta=np.zeros_like(other)
        for key in np.unique(group[left]):
            at=np.flatnonzero(group[left]==key)
            keep=[i for i in (done if arm==1 else visited) if group[i]==key]
            gp=PrefixGP(x.new_tensor(keep)[:,None],[labels[i][0] for i in keep],len(MISSION_SEGMENTS),kernel)
            if support is not None:
                support[at]=gp.n_complete>0
            pe,pg=gp.logs(x.new_tensor(left[at])[:,None])
            be,br,weight=calibration(hist.setdefault(key,[]))
            p=shifted(pe,x.new_tensor(be))
            direct[at]=p.exp().numpy()
            log_q[at]+=(p-shifted(pg,x.new_tensor(be))).numpy()
            theta[at]=coupling.coefficient(events.setdefault(key,[]))
            if pr is not None:
                p,_=fuse(p,shifted(pg,x.new_tensor(be)),shifted(x.new_tensor(pr[at]).log(),x.new_tensor(br)),weight)
            table[at]=torch.stack([p,pe,pg],dim=1).exp().numpy()
        base=table[:,0]*utility*other
        if support is not None:
            base[support]*=np.exp(log_bonus(np.log(table[support,0])))
        factor=np.ones_like(base)
        if warm and (coupled or trace):
            factor=coupling.log_factor(*(torch.from_numpy(a) for a in (-gap/sd,log_q,theta))).exp().numpy()
        pick=np.argmax(base*factor if coupled else base)
        i=left[pick]
        if trace:
            # Freeze all recommendations before settling the chosen observation.
            # Shadow recommendations never supply a training label.
            comparison=dict(product=base,joint=base*factor)
            if arm==0 and not coupled:
                masked=PrefixGP(x.new_tensor(done)[:,None],[labels[j][0] for j in done],
                                len(MISSION_SEGMENTS),kernel)
                me,mg=masked.logs(x.new_tensor(left)[:,None])
                mb,mr,mw=calibration(mask_hist)
                mp,_=fuse(shifted(me,x.new_tensor(mb)),shifted(mg,x.new_tensor(mb)),
                          shifted(x.new_tensor(pr).log(),x.new_tensor(mr)),mw)
                comparison.update(masked=mp.exp().numpy()*utility*other,implicit=direct*utility*other)
            choices.append(dict(n=len(visited)+1,best=best,warm=warm,theta=float(theta[pick]),
                                picks={k:int(left[np.argmax(v)]) for k,v in comparison.items()}))
        visited.append(i)
        labels[i]=observe(i)
        v,ok,_,_,result=labels[i]
        hist[group[i]].append((table[pick,1],float(ok and math.fsum(v)<=1.),table[pick,2],
                               pr[pick] if pr is not None else None,float(ok)))
        if trace and arm==0 and not coupled:
            mask_hist.append((me[pick].exp().item(),float(ok and math.fsum(v)<=1.),
                              mg[pick].exp().item(),pr[pick],float(ok)))
        if warm and ok and (coupled or trace) and not data[i]["feedback"].get("stall_quarantine"):
            events[group[i]].append(coupling.innovation(best+gap[pick],sd[pick],math.exp(min(0.,log_q[pick])),
                                                       labels[i][3],result>0))
        curve.append(max(best,result))
    details={}
    if cbob or boundary:
        details=dict(first=next((n for n,i in enumerate(visited,1) if labels[i][-1]>0.),None))
        details["boundary" if boundary else "cbob"]=True
        if r9:
            details["r9"]=True
        if r10:
            details["r10"]=True
    if trace:
        # Only the post-run audit can access all unselected outcomes.
        outcomes=[observe(j) for j in range(len(data))]
        optimum=max(row[-1] for row in outcomes)
        for turn in choices:
            turn.update(opportunity=turn["best"]<optimum,
                        gain={k:max(0.,outcomes[j][-1]-turn["best"]) for k,j in turn["picks"].items()})
        details=dict(coupled=coupled,signed=signed,rank_start=rank_start,diverse=diverse,
                     unresolved=unresolved,steps=choices,optimum=optimum,
                     first=next((n for n,i in enumerate(visited,1) if labels[i][-1]>0.),None),
                     first_best=next((n for n,i in enumerate(visited,1) if labels[i][-1]==optimum),None))
    return dict(seed=seed,arm=ARMS[arm],best=[curve[n-9] for n in (16,32,48,64)],auc=float(np.mean(curve)),
                stops=sum(not labels[i][1] for i in visited[8:]),**details)


def summarize(results):
    """Use trajectories as the paired units. Same-state diagnostics are descriptive."""
    seeds=sorted({r["seed"] for r in results})
    index={(r["seed"],r["arm"],r["coupled"]):r for r in results}
    if not seeds or len(index)!=len(results) or len(index)!=len(seeds)*len(ARMS)*2:
        raise ValueError("Incomplete or duplicated paired runs")
    report=dict(seeds=seeds,checkpoints=[16,32,48,64],arms={},same_history={})
    for arm in ARMS:
        modes={}
        for mode,flag in (("product",False),("joint",True)):
            group=[index[s,arm,flag] for s in seeds]
            modes[mode]=dict(auc=float(np.mean([r["auc"] for r in group])),
                             best=np.mean([r["best"] for r in group],axis=0).tolist(),
                             first=[r["first"] for r in group],first_best=[r["first_best"] for r in group],
                             stops=[r["stops"] for r in group],per_seed_auc=[r["auc"] for r in group])
        delta=np.subtract(modes["joint"]["per_seed_auc"],modes["product"]["per_seed_auc"])
        modes["delta_auc"]=delta.tolist()
        report["arms"][arm]=modes
    # Never add hypothetical rewards to a trajectory. Separate one-step regrets
    # from the result of allowing subsequent training histories to diverge.
    live=[t for s in seeds for t in index[s,ARMS[0],False]["steps"] if t["opportunity"] and t["warm"]]
    for alt in ("joint","masked","implicit"):
        changed=[t for t in live if t["picks"]["product"]!=t["picks"][alt]]
        diff=[t["gain"][alt]-t["gain"]["product"] for t in changed]
        report["same_history"][alt]=dict(warm_opportunities=len(live),changed=len(changed),
            product_gain_sum=math.fsum(t["gain"]["product"] for t in changed),
            alternative_gain_sum=math.fsum(t["gain"][alt] for t in changed),
            alternative_better=sum(d>0. for d in diff),alternative_worse=sum(d<0. for d in diff))
    return report


def exclude_own(rows, ledger, seed):
    """Exclude all autonomous designs from this seed, even across duplicated IDs."""
    blocked={r["candidate_id"] for r in ledger if r["seed"]==seed and r["arm"]!="shared"}
    return [r for r in rows if r["candidate_id"] not in blocked]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--paired",action="store_true",help="Run both acquisitions, including same-history audits")
    parser.add_argument("--signed",action="store_true",help="Use separate signed margins instead of a pass label")
    parser.add_argument("--summary",action="store_true",help="Paired run with one compact JSON report")
    ranking=parser.add_mutually_exclusive_group()
    ranking.add_argument("--r10",action="store_true",help="R10 fixed-kernel calibration analogue")
    ranking.add_argument("--r9",action="store_true",help="R9 objective without latent dimensions and R8 weights")
    ranking.add_argument("--boundary",action="store_true",help="R8 two-group weights, implies --signed")
    ranking.add_argument("--cbob",action="store_true",help="R7 dynamic engineering weights, implies --signed")
    parser.add_argument("--holdout-own",action="store_true",help="Remove a seed's historical autonomous designs")
    cold=parser.add_mutually_exclusive_group()
    cold.add_argument("--rank-start",action="store_true",help="Offline cold-start rank sensitivity check")
    cold.add_argument("--diverse",action="store_true",help="Weight cold feasibility by design novelty")
    cold.add_argument("--unresolved",action="store_true",help="Cold novelty only near missing terminal margins")
    args=parser.parse_args()
    if (args.cbob or args.boundary or args.r9 or args.r10) and (args.paired or args.summary or args.diverse or args.rank_start or args.unresolved):
        parser.error("Use the selected acquisition separately from R6 and cold-start alternatives")
    if args.holdout_own and args.summary:
        parser.error("Holdout pools have different sizes, use per-run output")
    torch.set_num_threads(1)
    source=args.folder/"calls.jsonl.gz"
    if hashlib.sha256(source.read_bytes()).hexdigest()==N32:
        plan=json.loads((args.folder/"plan.json").read_bytes())
        unique={}
        with gzip.open(source) as archive:
            ledger=list(map(json.loads,archive))
        for r in ledger:
            # Charge only one visit per physical design in the finite pool.
            old=unique.setdefault(r["candidate_id"],r)
            if old is not r and ("shared" in (r["arm"],old["arm"]) or
                    old["feedback"]["usable"]!=r["feedback"]["usable"] or
                    not np.allclose(path(old),path(r),rtol=1.e-6,atol=1.e-8)):
                raise ValueError("Ambiguous duplicate")
        rows=list(unique.values())
    else:
        plan,rows=archived(args.folder)
        ledger=rows
    if len({r["candidate_id"] for r in rows})!=len(rows):
        raise ValueError("Duplicated historical candidates")
    paired=args.paired or args.summary
    results=[]
    with patch.object(mixed_gp,"_truncated_moments",fast):
        for seed in plan["seeds"]:
            pool=exclude_own(rows,ledger,seed) if args.holdout_own else rows
            for k in range(4):
                for coupled in ([False,True] if paired else [False]):
                    result=race(pool,plan["variables"],seed,k,coupled=coupled,trace=paired,
                                signed=args.signed,rank_start=args.rank_start,
                                diverse=args.diverse,unresolved=args.unresolved,cbob=args.cbob,boundary=args.boundary,r9=args.r9,r10=args.r10)
                    if args.holdout_own:
                        result.update(holdout_own=True,pool_size=len(pool))
                    if args.summary:
                        results.append(result)
                    else:
                        print(json.dumps(result,allow_nan=False),flush=True)
    if args.summary:
        print(json.dumps(dict(summarize(results),size=len(rows),signed=args.signed,
                              rank_start=args.rank_start,diverse=args.diverse,unresolved=args.unresolved),
                         allow_nan=False,indent=2))
