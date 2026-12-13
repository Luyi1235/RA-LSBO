"""Compare alternative scores on the same historical shortlists."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import sys
from statistics import mean


def read(paths):
    records=[]
    for p in paths:
        with p.open() as f:
            for row in csv.DictReader(f):
                for k in ("EI","best","native","energy","stall","residual","revised","gain","reproduction_error"):
                    row[k]=float(row[k])
                row["feasible"]=row["feasible"]=="True"
                row["i"]=int(row["i"])
                row["no_stall"]=row["native"]-row["stall"]
                row["no_energy"]=row["native"]-row["energy"]
                records.append(row)
    return records


def stats(lists):
    top=lambda field:[max(a,key=lambda r:r[field]) for a in lists]
    reference=top("native")
    out={"shortlists":len(lists),"opportunities":sum(x["gain"]>0 for x in top("gain"))}
    for field in ("native","revised","no_energy","no_stall","EI"):
        v=top(field)
        changed=[(x,y) for x,y in zip(v,reference) if x["key"]!=y["key"]]
        out[field]=dict(changed=len(changed),feasible=sum(x["feasible"] for x in v),
                        improved=sum(x["gain"]>0 for x in v),
                        mean_improvement_Wh=mean(x["gain"] for x in v),
                        better=sum(x["gain"]>y["gain"] for x,y in changed),
                        worse=sum(x["gain"]<y["gain"] for x,y in changed))
    return out


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["seed"],r["i"]].append(r)
    assert all(len(a)==len({x["key"] for x in a}) and 2<=len(a)<=3 for a in groups.values())
    report=dict(max_score_error=max(x["reproduction_error"] for x in rows))
    for lo,hi in [(9,32),(33,64),(9,64)]:
        sets=[a for (s,i),a in groups.items() if lo<=i<=hi]
        if sets:
            by_seed={s:stats([a for a in sets if a[0]["seed"]==s]) for s in sorted({a[0]["seed"] for a in sets})}
            report[f"{lo}-{hi}"]=dict(total=stats(sets),seeds=by_seed)
    return report


if __name__=="__main__":
    src=Path(sys.argv[1])
    print(json.dumps(summarize(read(sorted(src.glob("*.csv")) if src.is_dir() else [src])),indent=2))
