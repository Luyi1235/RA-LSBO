"""Observed bottlenecks and prequential risks on the six Case A development histories."""
import csv
import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from experiments.x57_stall_sensitivity.analyze import rows, SEEDS, SHARED, PILOT


def history(seed):
    history = rows(SHARED,seed,"shared",8) + rows(PILOT,seed,"response_full")
    history.sort(key=lambda x:x["i"])
    assert [r["i"] for r in history] == list(range(1,65))
    incumbent = None
    for r in history:
        f = r["objective_Wh"]
        r["gain"] = max(0.,incumbent-f) if f is not None and incumbent is not None else None
        if r["usable"] and (incumbent is None or f<incumbent):
            incumbent = f
    return history


def summarize(group, predictions):
    violations = Counter()
    counts = Counter()
    forecast = []
    for r in group:
        counts["n"]+=1
        if r["outcome"]=="engineering_energy_stop":
            counts["energy_stop"]+=1
            violations["usable_energy"]+=1
            continue
        if not r["completion"]:
            counts[r["outcome"]]+=1
            continue
        counts["complete"]+=1
        bad = {k for k,v in r["constraints"].items() if v>0}
        assert r["usable"] == (not bad)
        violations.update(bad)
        if not bad:
            counts["feasible"]+=1
        if (r["gain"] or 0)>0:
            counts["lower_than_incumbent"]+=1
            if not bad:
                counts["improved"]+=1
            elif bad=={"stall_speed"}:
                counts["blocked_only_by_stall"]+=1
            else:
                counts["blocked_other"]+=1
        pred=predictions.get((r["seed"],r["i"]))
        if pred:
            assert abs(float(pred["actual"])-r["constraints"]["stall_speed"])<1e-6
            forecast.append((r["gain"],int("stall_speed" not in bad),float(pred["original_p"]),float(pred["residual_p"])))
    out=dict(counts=dict(counts),known_violations=dict(violations))
    for k,ls in [("observed",forecast),("improvement_region",[x for x in forecast if (x[0] or 0)>0])]:
        if ls:
            out[k]=dict(n=len(ls),pass_count=sum(x[1] for x in ls),
                        brier_native=statistics.mean((y-p)**2 for _,y,p,q in ls),
                        brier_prior=statistics.mean((y-q)**2 for _,y,p,q in ls))
    return out


def main():
    with (HERE.parent/"x57_stall_probe/offline/posterior.csv").open() as f:
        pred={(int(x["seed"]),int(x["i"])):x for x in csv.DictReader(f) if x["mode"]=="response_full"}
    with ThreadPoolExecutor(max_workers=6) as pool:
        data=sum(pool.map(history,SEEDS),[])
    result=dict(sources=[PILOT,SHARED],new_calls=0)
    for lo,hi in [(1,8),(9,16),(17,32),(9,32),(33,64)]:
        part=[r for r in data if lo<=r["i"]<=hi]
        result[f"{lo}-{hi}"]=dict(total=summarize(part,pred),by_seed={s:summarize([r for r in part if r["seed"]==s],pred) for s in SEEDS})
    return result


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
