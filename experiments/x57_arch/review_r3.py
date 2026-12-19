"""Sequential old-flight diagnostics. No candidate search, evaluator or uploaded ledger writes."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from ra_lsbo.risk_core.mixed_gp import MixedGPSettings, MixedObservationGP
from ra_lsbo.risk_core.observations import OutputObservation
from ra_lsbo.x57_energy_stop import CAP_WH, DISPATCH_WH, first_crossing, prefix_energy
from .review_r2 import LEDGER, features, mat52, value


class FixedKernel(MixedObservationGP):
    def __init__(self, matrix, observations, mean, sd):
        self.matrix=matrix
        super().__init__(np.arange(len(observations))[:,None],observations,
                        settings=MixedGPSettings(prior_mean=mean,signal_variance=sd**2,
                         exact_noise=1e-4,stable_tail_moments=True,max_sweeps=120))
        if not self.diagnostics["converged"]:
            raise ValueError("Unresolved EP posterior")

    def _kernel(self,left,right):
        return self.settings.signal_variance*self.matrix[left[:,0].astype(int)[:,None],right[:,0].astype(int)]


def cut(row,cap):
    segments=row["worker_result"]["metrics"]["mission_solver_segments"]
    crossing=first_crossing(segments,cap)
    if crossing:
        segments=segments[:crossing["completed_segments"]]
    total,accepted=prefix_energy(segments)
    if len(accepted)<5 or (not crossing and not row["feedback"]["completion"]):
        raise ValueError("Unverified prefix")
    cruise=math.fsum(x["terminal_energy_Wh"] for x in accepted[:5])
    return cruise,total,not crossing


def matrices(rows,variables):
    ids={}
    x=np.array([features(r,variables,ids) for r in rows])
    n=(x.shape[1]-3)//2
    d=np.abs(x[:,None]-x[None,:])
    joint=mat52(np.linalg.norm(d[:,:,:2*n],axis=-1))
    axis=mat52(np.hypot(d[:,:,:n],d[:,:,n:2*n])).mean(2)
    common=[v["name"] for v in variables if v["kind"]=="continuous"]
    ix=[common.index(k) for k in ("wing_area","aspect_ratio","payload_kg")]
    wing=mat52(np.linalg.norm(d[:,:,ix],axis=-1))
    branch=d[:,:,-1]==0
    hierarchy=.25*(np.exp(-.5*d[:,:,-3]**2)+.5*((d[:,:,-2]==0)*1.+branch))
    previous=.25*(joint+axis)+hierarchy
    proposed=.5*(.5*wing+.25*(joint+axis))+hierarchy
    return joint,branch,previous,proposed


def forecast(rows,variables):
    joint,branch,previous,proposed=matrices(rows,variables)
    c,h,known,terminal=[],[],[],[]
    for i,r in enumerate(rows):
        cruise,total,complete=cut(r,DISPATCH_WH)
        if i>=8:
            def fit(kernel,obs,mean,sd):
                pred=FixedKernel(kernel,obs,mean,sd).predict([[i]])
                return np.array([pred["mean"][0],pred["variance"][0]])
            def masked(obs):
                return [o if ok else OutputObservation("missing",str(j),reason="hidden")
                        for j,(ok,o) in enumerate(zip(known,obs))]
            def chance(pair,threshold=DISPATCH_WH/CAP_WH):
                return float(ndtr((threshold-pair[0])/max(1.e-14,pair[1])**.5))
            rem=fit(joint,h,.15,.04)
            old=fit(previous,c,.81,.08)
            full=fit(proposed,c,.81,.08)
            a1=fit(proposed,masked(c),.81,.08)+fit(joint,masked(h),.15,.04)
            a2=fit(proposed*branch,c,.81,.08)+fit(joint*branch,h,.15,.04)
            a3=fit(joint,terminal,0.,.15)
            probs=[chance(v) for v in (old+rem,full+rem,a1,a2)]+[chance(a3,0.)]
            # Matched, fixed-kernel illustration only. No hidden objective in the prior.
            y_error=[np.nan,np.nan]
            if complete and sum(known)>=3:
                ix=np.flatnonzero(known)
                y=np.array([rows[j]["kg_per_kWh"] for j in ix])
                load=np.array([rows[j]["payload_kg"] for j in ix])
                factor=np.median(load/y)
                weight=np.linalg.solve(joint[np.ix_(ix,ix)]+.01*np.eye(len(ix)),joint[ix,i])
                y_error=[abs(r["kg_per_kWh"]-mu-weight@(y-trend)) for mu,trend in
                         ((y.mean(),y.mean()),(r["payload_kg"]/factor,load/factor))]
            yield [r["seed"],i+1,r["candidate"]["continuous"]["wing_area"],r["payload_kg"],
                   total<=DISPATCH_WH,*probs,abs(old[0]*CAP_WH-cruise),abs(full[0]*CAP_WH-cruise),*y_error]
        known.append(complete)
        c.append(OutputObservation("exact",str(i),value=cruise/CAP_WH))
        if complete:
            h.append(OutputObservation("exact",str(i),value=(total-cruise)/CAP_WH))
            terminal.append(OutputObservation("exact",str(i),value=total/DISPATCH_WH-1))
        else:
            h.append(OutputObservation("interval",str(i),lower=(total-cruise)/CAP_WH) if total>cruise
                     else OutputObservation("missing",str(i),reason="no_remainder"))
            terminal.append(OutputObservation("missing",str(i),reason="unobserved"))


def summarize(x):
    return dict(n=len(x),pass_n=int(sum(x[:,4])),brier=np.mean((x[:,5:10]-x[:,4,None])**2,axis=0).round(5).tolist(),
                cruise_MAE_Wh=x[:,10:12].mean(axis=0).round(1).tolist(),
                eta_n=int(np.isfinite(x[:,12]).sum()),
                eta_MAE=np.nanmean(x[:,12:],axis=0).round(5).tolist() if np.isfinite(x[:,12]).any() else None)


def review(folder):
    path=folder/"calls.jsonl.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=LEDGER:
        raise ValueError("Unexpected archive")
    plan=json.loads((folder/"plan.json").read_text(encoding="utf-8"))
    rows=list(map(json.loads,gzip.open(path)))
    result={"Brier_order":["R2_geometry","R3_geometry","A1","A2","A3"],"budget":{}}
    region=[r for r in rows if r["arm"]!="shared" and 9.5<=r["candidate"]["continuous"]["wing_area"]<14.]
    frontier=.97*max(map(value,rows))
    for cap in (CAP_WH,DISPATCH_WH,44000.):
        def rescore(r):
            total,seg=prefix_energy(r["worker_result"]["metrics"]["mission_solver_segments"])
            return math.fsum(s["terminal_energy_Wh"] for s in seg[:10])>cap,total<=cap and bool(value(r))
        pairs=[rescore(r) for r in region]
        result["budget"][int(cap)]=dict(n=len(region),stop=sum(s for s,_ in pairs),usable=sum(k for _,k in pairs),
            dual=sum(k and r["candidate"]["discrete"]["prop_layout"]=="tip_plus_lift" for r,(_,k) in zip(region,pairs)),
            top=sum(k and value(r)>=frontier for r,(_,k) in zip(region,pairs)))
    series=[]
    for arm in plan["arms"]:
        v=[]
        for seed in plan["seeds"]:
            history=sorted([r for r in rows if r["seed"]==seed and r["arm"] in ("shared",arm)],
                           key=lambda r:r["evaluation"])
            if [r["evaluation"] for r in history]!=list(range(1,33)):
                raise ValueError("Interrupted history")
            v.extend(forecast(history,plan["variables"]))
        series.extend(v)
        x=np.array(v)
        result[arm]=summarize(x)
        if arm=="RA-LSBO":
            result["230003_tail"]=summarize(x[(x[:,0]==230003)&(x[:,1]>16)])
    x=np.asarray(series)
    result["all"]=summarize(x)
    result["seeds"]={s:summarize(x[x[:,0]==s]) for s in plan["seeds"]}
    result["overlap"]=summarize(x[(x[:,2]>=9.5)&(x[:,2]<=14.)&(x[:,3]>=41.)])
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    print(json.dumps(review(parser.parse_args().archive),indent=2))
