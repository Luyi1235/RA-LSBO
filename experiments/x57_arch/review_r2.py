"""Development audit on the original N32 archive. No optimization or MDA.

The prefix diagnostic fixes the old design sequence. It deliberately omits
unavailable latent vectors. It cannot predict the new BO trajectory.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import statistics as st
import numpy as np
from scipy.spatial.distance import cdist

from ra_lsbo.support_search import schedule
from ra_lsbo.x57_cold_sampling import risk_coordinates
from ra_lsbo.x57_energy_stop import CAP_WH, MISSION_SEGMENTS, prefix_energy

LEDGER="9fae68c72eca56bfb1a5812b27c5f242c0307805d35cb9412f659072ee475eb0"
LAYOUTS=("wingtip","leading_edge_distributed","tip_plus_lift")


def value(r):
    return r["kg_per_kWh"] if r["feedback"]["usable"] else 0.


def features(r, variables, ids):
    x=r["candidate"]
    a=x["discrete"]
    u,m=[],[]
    for v in variables:
        if v["kind"]=="continuous":
            active=all(a[k] in values for k,values in v["active_when"].items())
            l,h=v["bounds"]
            u.append(active*(x["continuous"][v["name"]]-l)/(h-l))
            m.append(int(active))
    branch=ids.setdefault(tuple(sorted(a.items())),len(ids))
    return u+m+list(risk_coordinates(a,branch))


def cruise(r):
    seg=prefix_energy(r["worker_result"]["metrics"]["mission_solver_segments"])[1]
    n=MISSION_SEGMENTS.index("cruise")+1
    if len(seg)<n:
        raise ValueError("Missing cruise prefix")
    return sum(z["terminal_energy_Wh"] for z in seg[:n])


def mat52(distance):
    z=distance*5**.5/.5
    return (1+z+z*z/3)*np.exp(-z)


def forecast(history, variables):
    """Old and mixed geometry blocks, known through t-1, predict t in Wh."""
    ids={}
    x=np.array([features(r,variables,ids) for r in history])
    y=np.array([cruise(r) for r in history])
    d=np.abs(x[:,None]-x[None,:])
    n=(x.shape[1]-3)//2
    joint=mat52(cdist(x[:,:-3],x[:,:-3]))
    axis=mat52(np.hypot(d[:,:,:n],d[:,:,n:2*n])).mean(2)
    shared=.25*(np.exp(-.5*d[:,:,-3]**2)+.5*((d[:,:,-2]==0)*1.+(d[:,:,-1]==0)))
    by_kernel=[]
    for geometry in (joint,(joint+axis)/2):
        k=.5*geometry+shared
        error=[]
        for i in range(8,len(y)):
            prior=.81*CAP_WH
            a=k[:i,:i]+np.eye(i)*(.0001**2+1e-10)/.08**2
            mu=prior+k[i,:i]@np.linalg.solve(a,y[:i]-prior)
            error.append(abs(mu-y[i]))
        by_kernel.append(error)
    return np.array(by_kernel).T


def review(folder):
    data=(folder/"calls.jsonl.gz").read_bytes()
    if hashlib.sha256(data).hexdigest()!=LEDGER:
        raise ValueError("Expected original Case B Current N32")
    rows=list(map(json.loads,gzip.decompress(data).splitlines()))
    plan=json.loads((folder/"plan.json").read_bytes())
    if len(rows)!=len({r["call_id"] for r in rows}) or len(rows)!=624:
        raise ValueError("Wrong archive")
    paid=[r for r in rows if r["arm"]!="shared"]
    dual=[r for r in rows if r["candidate"]["discrete"]["prop_layout"]==LAYOUTS[2]]
    print("Dual outcomes including initialization",Counter(r["feedback"]["outcome"] for r in dual))
    for attr in ("aux_I_ratio","main_I_ratio","aux_load"):
        bad=[r for r in dual if r.get("low_speed",{}).get(attr,0.)>1.]
        print(attr,len(bad),min((r["candidate"]["continuous"]["depart_command"] for r in bad),default=None))
    for layout in LAYOUTS:
        subset=[r for r in paid if r["candidate"]["discrete"]["prop_layout"]==layout]
        print(layout,len(subset),sum(value(r)>0 for r in subset),max(map(value,subset)),
              sum(value(r)>=.97*max(map(value,paid)) for r in subset))
    for lo,hi in ((9.,9.5),(9.5,14.),(14.,17.1)):
        group=[r for r in paid if lo-1e-8<=r["candidate"]["continuous"]["wing_area"]<hi-1e-8]
        print("Area",lo,hi,len(group),sum(value(r)>0 for r in group))
    errors=[]
    for arm in plan["arms"]:
        values=[]
        for seed in plan["seeds"]:
            g=sorted((r for r in rows if r["seed"]==seed and r["arm"] in ("shared",arm)),
                     key=lambda r:r["evaluation"])
            if [r["evaluation"] for r in g]!=list(range(1,33)):
                raise ValueError("Broken sequence")
            values.append(max(map(value,g)))
            if arm!="RA-LSBO":
                continue
            errors.append(forecast(g,plan["variables"]))
            hits=[i+1 for i in range(8,32) if schedule(g[:i])[1] and
                  g[i]["proposal"]["risk_stage"]=="performance"]
            print(seed,"prefix MAE Wh",errors[-1].mean(0),"historical triggers",hits)
            if seed==230003:
                tail=[r for r in g[16:] if abs(r["candidate"]["continuous"]["wing_area"]-17.)<8.e-8]
                print("Upper-bound outcomes",Counter(r["feedback"]["outcome"] for r in tail),
                      "N17-32 MAE Wh",errors[-1][8:].mean(0))
                for term in ("completion","log_ei","usable_energy"):
                    print(term,"strict flips",sum(r["proposal"]["risk_audit"]["final"]
                          ["effects"][term]["strict_flip"] for r in tail))
        print(arm,values,st.mean(values),st.median(values))
    print("RA-LSBO MAE Wh",np.mean(errors,axis=(0,1)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    review(parser.parse_args().archive)
