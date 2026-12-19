"""Read-only Case B first-passage analysis for real archives or the R3 finite pool."""
import argparse
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ARMS=("RA-LSBO","no_partial_energy","local_risk","no_risk_head")
FRACTIONS=(.97,.99,1.)


def measured(folder):
    """Check each real call once, then attach the same shared start to all four arms."""
    sums={line[66:]:line[:64] for line in (folder/"SHA256SUMS.txt").read_text().splitlines()}
    def data(name):
        buf=(folder/name).read_bytes()
        if hashlib.sha256(buf).hexdigest()!=sums[name]:
            raise ValueError("Digest mismatch for "+name)
        return buf
    plan=json.loads(data("plan.json"))
    report=json.loads(data("report.json"))
    if (plan["case"]!="B" or plan["stage"]!="ablation" or tuple(plan["arms"])!=ARMS
            or plan["initial"]!=8 or report["code"]!=plan["code"] or report["replayed_calls"]):
        raise ValueError("Expected one fresh four-arm Case B archive")
    n=report["checkpoint"]
    rows={}
    for r in map(json.loads,gzip.decompress(data("calls.jsonl.gz")).splitlines()):
        key=(r["seed"],r["arm"],r["evaluation"])
        dt=datetime.fromisoformat(r["finished_at_utc"])-datetime.fromisoformat(r["started_at_utc"])
        score=r["kg_per_kWh"] if r["feedback"]["usable"] else 0.
        if key in rows or dt.total_seconds()<0 or r.get("diagnostic_only") or (r["feedback"]["usable"]
                and not (score and math.isfinite(score) and score>0)):
            raise ValueError("Invalid call "+str(key))
        rows[key]=(score,dt.total_seconds()/60,r["candidate_id"])
    seeds=plan["seeds"]
    if n not in plan["checkpoints"] or len(rows)!=len(seeds)*(8+4*(n-8)) or len(rows)!=report["new_calls"]:
        raise ValueError("Inconsistent checkpoint or call count")
    traces={}
    for s in seeds:
        for a in ARMS:
            seq=[rows[s,"shared" if i<=8 else a,i] for i in range(1,n+1)]
            vals,minutes,ids=zip(*seq)
            traces[s,a]=dict(values=vals,minutes=minutes,indices=ids)
    return traces


def projected(folder,price):
    """Rerun exactly the existing fixed-pool ranking. No measured time is inferred."""
    from .bank_r3 import inputs, race
    traces={}
    ref=None
    for job in inputs(folder,price):
        ref=max(x[3] for x in job[3])
        for row in race(job,return_trace=True):
            traces[row["seed"],ARMS[row["arm"]]]=row
    return traces,ref


def first_hit(trace,target):
    values=trace["values"]
    at=next((i for i,v in enumerate(values,1) if v>=target),None)
    costs=trace.get("minutes")
    return dict(n=at,worker_min_after_initial=sum(costs[8:at]) if costs is not None and at else None)


def contrast(left,right):
    """Common budget. Missing means right-censored, never replace it by N+1."""
    both=[(x,y) for x,y in zip(left,right) if x["n"] and y["n"]]
    d=[x["n"]-y["n"] for x,y in both]
    minutes=[x["worker_min_after_initial"]-y["worker_min_after_initial"] for x,y in both
             if x["worker_min_after_initial"] is not None and y["worker_min_after_initial"] is not None]
    return dict(both_hit=len(d),earlier=sum(v<0 for v in d),same=sum(v==0 for v in d),
                later=sum(v>0 for v in d),only_ra=sum(bool(x["n"]) and not y["n"] for x,y in zip(left,right)),
                only_control=sum(bool(y["n"]) and not x["n"] for x,y in zip(left,right)),
                neither=sum(not x["n"] and not y["n"] for x,y in zip(left,right)),
                median_delta_n_both=median(d) if d else None,
                median_delta_worker_min_both=median(minutes) if minutes else None)


def summarize(traces,ref):
    if not math.isfinite(ref) or ref<=0:
        raise ValueError("A positive, common feasible reference is required")
    seeds=sorted({key[0] for key in traces})
    n=len(traces[seeds[0],ARMS[0]]["values"])
    arms={}
    for a in ARMS:
        group=[traces[s,a] for s in seeds]
        for s,t in zip(seeds,group):
            if len(t["values"])!=n or t["indices"][:8]!=traces[s,ARMS[0]]["indices"][:8]:
                raise ValueError("Unmatched horizons or starts")
        arm=dict(first_feasible=[next((i for i,v in enumerate(t["values"],1) if v>0),None) for t in group],
                 final=[max(t["values"]) or None for t in group],
                 final_ids=[t["indices"][t["values"].index(max(t["values"]))] if max(t["values"]) else None
                            for t in group])
        if "minutes" in group[0]:
            arm["mean_worker_min_after_initial"]=mean(sum(t["minutes"][8:]) for t in group)
        arms[a]=arm
    targets=[]
    for frac in FRACTIONS:
        hits={a:[first_hit(traces[s,a],frac*ref) for s in seeds] for a in ARMS}
        count={a:{str(k):sum(h["n"] is not None and h["n"]<=k for h in hs)
                  for k in (16,32,48,64) if k<=n} for a,hs in hits.items()}
        # An uncensored mean is reported only for complete attainment.
        avg={a:mean(h["n"] for h in hs) if all(h["n"] for h in hs) else None for a,hs in hits.items()}
        targets.append(dict(fraction=frac,threshold=frac*ref,hits=hits,counts=count,mean_n_if_all=avg,
                            paired={a:contrast(hits[ARMS[0]],hits[a]) for a in ARMS[1:]}))
    return dict(seeds=seeds,budget=n,reference=ref,arms=arms,targets=targets)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    opt=parser.add_mutually_exclusive_group()
    opt.add_argument("--price",type=int,choices=(19,22,25),help="Offline projected R3 pool only")
    opt.add_argument("--reference",type=float,help="One frozen reference for every real checkpoint")
    args=parser.parse_args()
    if args.price is None:
        traces=measured(args.archive)
        ref=args.reference
        kind="measured_frozen_reference"
        if ref is None:
            ref=max(max(t["values"]) for t in traces.values())
            kind="measured_retrospective_pooled_reference"
    else:
        traces,ref=projected(args.archive,args.price)
        kind="projected_finite_pool_no_physical_evaluations"
    print(json.dumps(dict(source=kind,price=args.price,**summarize(traces,ref)),allow_nan=False,indent=2))
