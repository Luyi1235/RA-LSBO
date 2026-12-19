"""Finite archived pool stress test of four energy factors, never used in BO.

No RCAIDE, latent reconstruction, SLSQP, learned hyperparameters or completion
head. Hold the other acquisition terms fixed to isolate energy ranking.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .review_r3 import CAP_WH, DISPATCH_WH, FixedKernel, LEDGER, OutputObservation, cut, matrices, value


def race(args, *, return_trace=False):
    seed,order,load,labels,joint,branch,k=args
    results=[]
    for arm in range(4):
        visited=list(order)
        trace=[]
        for n in range(8,64):
            ix=np.array(visited)
            left=np.setdiff1d(np.arange(len(load)),ix)
            full=np.array([labels[i][2] for i in ix])
            exact=ix[full]
            best=max(labels[i][3] for i in ix)
            # Missing objectives and post-stop measurements are withheld.
            def predict(matrix,obs,mu,sd):
                perm=np.r_[ix,left]
                pred=FixedKernel(matrix[np.ix_(perm,perm)],obs,mu,sd).predict(
                    np.arange(n,len(load))[:,None])
                return np.stack([pred["mean"],pred["variance"]])
            a,b=[],[]
            for i in ix:
                c,t,ok,*_=labels[i]
                mask=OutputObservation("missing",str(i),reason="unavailable")
                if arm==3:
                    a.append(OutputObservation("exact",str(i),value=t/DISPATCH_WH-1) if ok else mask)
                elif arm==1 and not ok:
                    a.append(mask)
                    b.append(mask)
                else:
                    a.append(OutputObservation("exact",str(i),value=c/CAP_WH))
                    b.append(OutputObservation("exact",str(i),value=(t-c)/CAP_WH) if ok else
                             OutputObservation("interval",str(i),lower=(t-c)/CAP_WH) if t>c else mask)
            if arm==3:
                mean,var=predict(joint,a,0.,.15)
            else:
                mean,var=predict(k*branch if arm==2 else k,a,.81,.08)+predict(
                    joint*branch if arm==2 else joint,b,.15,.04)
                mean-=DISPATCH_WH/CAP_WH
            energy=ndtr(-mean/np.sqrt(np.maximum(var,1e-14)))
            utility=1.
            other=.5
            if len(exact):
                # Same cheap non-energy feasibility proxy and objective GP for all variants.
                block=joint[np.ix_(exact,exact)]+.01*np.eye(len(exact))
                cross=joint[np.ix_(exact,left)]
                weights=np.linalg.solve(block,cross)
                passed=np.array([labels[i][4] for i in exact],dtype=float)
                other=np.clip(.5+(passed-.5)@weights,.02,.98)
                if best>0 and len(exact)>=3:
                    y=np.array([labels[i][5] for i in exact])
                    ref=np.median(load[exact]/y)
                    residual=y-load[exact]/ref
                    improvement=load[left]/ref+residual@weights-best
                    sigma=max(.01,residual.std())*np.sqrt(np.maximum(1.-(cross*weights).sum(axis=0),1e-12))
                    z=improvement/sigma
                    utility=np.maximum(0.,improvement*ndtr(z)+sigma*np.exp(-.5*z*z)/np.sqrt(2*np.pi))
            selected=left[np.argmax(utility*other*energy)]
            visited.append(selected)
            trace.append(max(best,labels[selected][3]))
        if return_trace:
            # Post-run logging only. Preserve the unrounded score and pool
            # index for each call, including the shared starting set.
            results.append(dict(seed=seed,arm=arm,indices=list(map(int,visited)),
                                values=[float(labels[i][3]) for i in visited]))
            continue
        results.append(dict(seed=seed,arm=arm,best=[round(trace[i-9],6) for i in (16,32,48,64)],
                            average_best=round(float(np.mean(trace)),6),
                            stops=sum(not labels[i][2] for i in visited[8:])))
    return results


def project_load(row,price):
    """Sensitivity envelope only. Freeze the old rotors and all other margins.

    P0.9 bridge slopes per kg added before the wing iteration, with a uniform
    power floor. The linear extrapolation is not a new aircraft evaluation.
    """
    from ra_lsbo.x57_energy_stop import prefix_energy
    previous=row["payload_kg"]
    load=41.+2*(previous-41.)
    extra=load-previous+max(0.,40.-row["hardware"]["mass"]["main"]["motor_kg"])
    cost=price*extra
    _,seg=prefix_energy(row["worker_result"]["metrics"]["mission_solver_segments"])
    # Approximate allocation by cumulative discharge with a fixed reference,
    # so that a hidden tail never participates in an earlier observation.
    amounts=np.cumsum([v["terminal_energy_Wh"] for v in seg])
    amounts+=cost*np.minimum(amounts/DISPATCH_WH,1.)
    stop=np.flatnonzero(amounts[:10]>DISPATCH_WH)
    total=amounts[stop[0]] if len(stop) else amounts[-1]
    ok=not len(stop) and bool(row["feedback"]["completion"])
    f=row["feedback"]
    other=ok and not f.get("stall_quarantine") and all(
        v is not None and v+(.012*extra if name=="stall_speed" else 0.)<=0
        for name,v in f["constraints"].items() if name!="usable_energy")
    eta=load*1000./(f["objective_Wh"]+1.06*cost) if ok else None
    return (amounts[4],total,ok,eta if other and total<=DISPATCH_WH else 0.,bool(other),eta),load


def inputs(folder,price=None):
    path=folder/"calls.jsonl.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=LEDGER:
        raise ValueError("Unknown source")
    plan=json.loads((folder/"plan.json").read_text(encoding="utf-8"))
    rows=[r for r in map(json.loads,gzip.open(path)) if
          9.5<=r["candidate"]["continuous"]["wing_area"]<=14. and r["payload_kg"]>=41.]
    if len(rows)!=len({r["candidate_id"] for r in rows}):
        raise ValueError("Repeated design")
    if price is not None:
        for v in plan["variables"]:
            if v["name"]=="payload_kg":
                v["bounds"]=[41.,82.]
            if v["name"]=="wing_area":
                v["bounds"]=[9.5,14.]
            if v["name"]=="tip_prop_diameter":
                v["bounds"]=[1.72*.82,1.9]
        for r in rows:
            r["candidate"]["continuous"]["payload_kg"]=41.+2*(r["payload_kg"]-41.)
    joint,branch,_,k=matrices(rows,plan["variables"])
    labels=[]
    for r in rows:
        if price is not None:
            label,projected=project_load(r,price)
            labels.append(label)
            r["payload_kg"]=projected
            continue
        c,t,ok=cut(r,DISPATCH_WH)
        other=ok and not r["feedback"].get("stall_quarantine") and all(
            v is not None and v<=0 for name,v in r["feedback"]["constraints"].items() if name!="usable_energy")
        labels.append((c,t,ok,value(r) if ok and t<=DISPATCH_WH else 0.,bool(other),
                       r["kg_per_kWh"] if ok else None))
    load=np.array([r["payload_kg"] for r in rows])
    layout=np.array([r["candidate"]["discrete"]["prop_layout"] for r in rows])
    for index,seed in enumerate(plan["seeds"]):
        rng=np.random.default_rng(seed)
        order=[]
        for j in range(8):
            group=np.unique(layout)[(index+j)%3]
            levels=(52.,56.375) if price is None else (63.,71.75)
            band=load<levels[0] if j<3 else load>=levels[1] if j<6 else load>0
            pool=np.setdiff1d(np.flatnonzero((layout==group)&band),order)
            order.append(int(rng.choice(pool)))
        yield seed,order,load,labels,joint,branch,k


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--price",type=int,choices=(19,22,25))
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for result in pool.map(race,inputs(args.archive,args.price)):
            print(json.dumps(result),flush=True)
