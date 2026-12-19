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

from ra_lsbo.risk_core import mixed_gp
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


def race(data,variables,seed,arm):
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
    while len(visited)<64:
        left=np.setdiff1d(np.arange(len(data)),visited)
        done=[i for i in visited if labels[i][1]]
        best=max(v[-1] for v in labels.values())
        utility=other=np.ones(len(left))
        if done:
            cross=joint[np.ix_(done,left)]
            w=np.linalg.solve(joint[np.ix_(done,done)]+.01*np.eye(len(done)),cross)
            risk=joint*branch if local else joint
            h=np.linalg.solve(risk[np.ix_(done,done)]+.01*np.eye(len(done)),risk[np.ix_(done,left)])
            other=np.clip(.5+(np.array([labels[i][2] for i in done],float)-.5)@h,.02,.98)
            if best and len(done)>=3:
                y=np.array([labels[i][3] for i in done])
                gap=y.mean()+(y-y.mean())@w-best
                sd=max(.01,y.std())*np.sqrt(np.maximum(1.-(w*cross).sum(0),1.e-12))
                utility=gap*ndtr(gap/sd)+sd*np.exp(-.5*(gap/sd)**2)/math.sqrt(2.*math.pi)
        pr=None
        if arm!=3:
            ix=np.r_[visited,left]
            obs=[OutputObservation("interval",str(i),upper=0.,upper_inclusive=False) if labels[i][1] else
                 OutputObservation("interval",str(i),lower=0.) for i in visited]
            pred=FixedKernel(classifier[np.ix_(ix,ix)],obs,0.,1.).predict(np.arange(len(visited),len(x))[:,None])
            pr=np.clip(ndtr(-pred["mean"]/np.sqrt(pred["variance"])),EPS,1.-EPS)
        table=np.zeros((len(left),3))
        for key in np.unique(group[left]):
            at=np.flatnonzero(group[left]==key)
            keep=[i for i in (done if arm==1 else visited) if group[i]==key]
            gp=PrefixGP(x.new_tensor(keep)[:,None],[labels[i][0] for i in keep],len(MISSION_SEGMENTS),kernel)
            pe,pg=gp.logs(x.new_tensor(left[at])[:,None])
            be,br,weight=calibration(hist.setdefault(key,[]))
            p=shifted(pe,x.new_tensor(be))
            if pr is not None:
                p,_=fuse(p,shifted(pg,x.new_tensor(be)),shifted(x.new_tensor(pr[at]).log(),x.new_tensor(br)),weight)
            table[at]=torch.stack([p,pe,pg],dim=1).exp().numpy()
        pick=np.argmax(table[:,0]*utility*other)
        i=left[pick]
        visited.append(i)
        labels[i]=observe(i)
        v,ok,_,_,result=labels[i]
        hist[group[i]].append((table[pick,1],float(ok and math.fsum(v)<=1.),table[pick,2],
                               pr[pick] if pr is not None else None,float(ok)))
        curve.append(max(best,result))
    return dict(seed=seed,arm=ARMS[arm],best=[curve[n-9] for n in (16,32,48,64)],auc=float(np.mean(curve)),
                stops=sum(not labels[i][1] for i in visited[8:]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    source=args.folder/"calls.jsonl.gz"
    if hashlib.sha256(source.read_bytes()).hexdigest()==N32:
        plan=json.loads((args.folder/"plan.json").read_bytes())
        unique={}
        for r in map(json.loads,gzip.open(source)):
            # Charge only one visit per physical design in the finite pool.
            old=unique.setdefault(r["candidate_id"],r)
            if old is not r and ("shared" in (r["arm"],old["arm"]) or
                    old["feedback"]["usable"]!=r["feedback"]["usable"] or
                    not np.allclose(path(old),path(r),rtol=1.e-6,atol=1.e-8)):
                raise ValueError("Ambiguous duplicate")
        rows=list(unique.values())
    else:
        plan,rows=archived(args.folder)
    if len({r["candidate_id"] for r in rows})!=len(rows):
        raise ValueError("Duplicated historical candidates")
    with patch.object(mixed_gp,"_truncated_moments",fast):
        for seed in plan["seeds"]:
            for k in range(4):
                print(json.dumps(race(rows,plan["variables"],seed,k),allow_nan=False),flush=True)
