"""Prequential risk diagnostics on fixed trajectories, never a new objective search."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch

from ra_lsbo.partial_refinement.posterior import group_divisors
from ra_lsbo.risk_core.observations import OutputObservation
from ra_lsbo.risk_core.staged import EPS, PrefixGP, calibration, fuse, shifted
from ra_lsbo.x57_cold_risk import _kernel
from ra_lsbo.x57_energy_stop import DISPATCH_WH, MISSION_SEGMENTS, first_crossing, prefix_energy, verified_stop
from .policies import ARMS, require
from .review_r2 import LEDGER as N32, features
from .review_r3 import FixedKernel, matrices
from .review_r4 import LEDGER as N16


def path(row):
    raw=row["worker_result"]
    if not row["feedback"]["completion"]:
        require(verified_stop(raw) is not None,"Unexpected incomplete run")
    segments=raw["metrics"]["mission_solver_segments"]
    cut=first_crossing(segments,DISPATCH_WH)
    n=cut["completed_segments"] if cut else len(MISSION_SEGMENTS)
    _,s=prefix_energy(segments[:n])
    require(len(s)==n,"Incomplete telemetry")
    return [v["terminal_energy_Wh"]/DISPATCH_WH for v in s]


def binary(matrix,labels,keep,j):
    if not keep:
        return .5
    ix=keep+[j]
    pred=FixedKernel(matrix[np.ix_(ix,ix)],[labels[i] for i in keep],0.,1.).predict([[len(keep)]])
    return float(np.clip(ndtr(-pred["mean"][0]/math.sqrt(pred["variance"][0])),EPS,1.-EPS))


def one(seq,variables):
    ids={}
    x=torch.tensor([features(t,variables,ids) for t in seq],dtype=torch.double)
    n=(x.shape[1]-3)//2
    scales=x.new_tensor(.5*group_divisors(2*n+4,n,.4,1.5)[:2*n])
    classifier=_kernel(x,x,scales).numpy()
    resource=x.new_tensor(matrices(seq,variables)[2])
    def kernel(a,b):
        return resource[a[:,0,None].long(),b[:,0].long()]
    paths=[]
    labels=[]
    history=[{} for _ in ARMS]
    for j,item in enumerate(seq):
        this=path(item)
        arrived=len(this)==len(MISSION_SEGMENTS)
        y=int(arrived and math.fsum(this)<=1.)
        if j>=8:
            global_pr=binary(classifier,labels,list(range(j)),j)
            probs=[]
            for k in range(4):
                key=int(x[j,-1]) if k==2 else None
                keep=[i for i in range(j) if key is None or int(x[i,-1])==key]
                pr=None if k==3 else binary(classifier,labels,keep,j) if k==2 else global_pr
                if k==1:
                    keep=[i for i in keep if len(paths[i])==len(MISSION_SEGMENTS)]
                gp=PrefixGP(x.new_tensor(keep)[:,None],[paths[i] for i in keep],len(MISSION_SEGMENTS),kernel)
                e,g=gp.logs(x.new_tensor([[j]]))
                events=history[k].setdefault(key,[])
                be,br,w=calibration(events)
                p=shifted(e,x.new_tensor(be))
                if pr is not None:
                    p,_=fuse(p,shifted(g,x.new_tensor(be)),shifted(x.new_tensor(pr).log(),x.new_tensor(br)),w)
                probs.append(p.exp().item())
                events.append((e.exp().item(),y,g.exp().item(),pr,float(arrived)))
            yield [y,*probs]
        paths.append(this)
        labels.append(OutputObservation("interval",str(j),upper=0.,upper_inclusive=False) if arrived
                      else OutputObservation("interval",str(j),lower=0.))


def review(folder):
    ledger=(folder/"calls.jsonl.gz").read_bytes()
    end={N16:16,N32:32}[hashlib.sha256(ledger).hexdigest()]
    rows=list(map(json.loads,gzip.decompress(ledger).splitlines()))
    plan=json.loads((folder/"plan.json").read_bytes())
    require(tuple(plan["arms"])==ARMS and len(set(plan["seeds"]))==6,"Unexpected comparison")
    stats={}
    for seed in plan["seeds"]:
        checks=[]
        for arm in ARMS:
            seq=sorted([r for r in rows if r["seed"]==seed and r["arm"] in ("shared",arm)],
                       key=lambda r:r["evaluation"])
            require([r["evaluation"] for r in seq]==list(range(1,end+1)),"Broken history")
            checks.extend(one(seq,plan["variables"]))
        x=np.asarray(checks)
        stats[seed]=((x[:,1:]-x[:,:1])**2).mean(0).tolist()
    return dict(n_queries=6*4*(end-8),arms=ARMS,brier=np.mean(list(stats.values()),axis=0).tolist(),
                brier_by_seed=stats,virtual_recensor=end==32,latent_restored=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    torch.set_num_threads(1)
    print(json.dumps(review(parser.parse_args().folder),allow_nan=False))
