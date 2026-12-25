"""Read-only audit of complete checkpoint chains. Never infer an objective after a cut."""
import csv
import json
import hashlib
import os
from statistics import median
import numpy as np
from scipy.stats import binomtest


def digest(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,allow_nan=False).encode()).hexdigest()


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read(folder, seed, arm, initial, manifest, nodes):
    folder = folder / f"{seed}-{arm}"
    if not (folder/"header.json").exists():
        return [],[]
    header = json.loads((folder/"header.json").read_text())
    if (header["seed"],header["arm"],header["manifest"],header["code"]) != (
            seed,arm,manifest,os.environ["V04_CODE"]):
        raise ValueError(f"Foreign run {folder}")
    previous = digest(header)
    raw = list(initial)
    completed = []
    for i,path in enumerate(sorted(folder.glob("N*.json")),9):
        r = json.loads(path.read_text())
        seal = r.pop("seal")
        row = r["raw"]
        if (path.name!=f"N{i:02}.json" or i>64 or row["n"]!=i or
            (r["seed"],r["arm"],r["n"],r["previous"])!=(seed,arm,i,previous)
            or digest(r)!=seal or row["complete"]!=(row["minutes"] is not None)
            or row["feasible"]!=(row["status"]=="feasible")):
            raise ValueError(f"Broken receipt {path}")
        previous = seal
        raw.append(row)
        marker = folder/f"done-{i}.json"
        if i in nodes and marker.exists():
            if json.loads(marker.read_text())["last"]!=seal:
                raise ValueError(f"Broken checkpoint {path}")
            completed.append(i)
    return raw,completed


def metrics(raw,n):
    valid = [r for r in raw[:n] if r["feasible"]]
    return dict(best_min=min((r["minutes"] for r in valid),default=None),
                first_feasible=valid[0]["n"] if valid else None,
                feasible=sum(r["feasible"] for r in raw[8:n]),
                stopped=sum(not r["complete"] for r in raw[8:n]))


def report(root,folder,seeds,arms,nodes,manifest):
    out = folder/"tables"
    out.mkdir(parents=True,exist_ok=True)
    cells,progress,results = {},[],[]
    for seed in seeds:
        ra = [json.loads(line) for line in (root/f"logs/{seed}-RA.jsonl").read_text().splitlines()]
        for n in nodes:
            cells[seed,"RA",n] = metrics(ra,n)
        for a in arms:
            raw,done = read(folder/"receipts",seed,a,ra[:8],manifest,nodes)
            pending = (folder/"receipts"/f"{seed}-{a}"/"pending.json").exists()
            progress.append(dict(seed=seed,arm=a,added=max(0,len(raw)-8),
                                 last_checkpoint=max(done,default=0),pending=pending))
            for n in done:
                cells[seed,a,n]=metrics(raw,n)
    table(out/"progress.csv",progress)
    table(out/"per_seed.csv",[dict(seed=s,arm=a,n=n,**v) for (s,a,n),v in cells.items()])
    for n in nodes:
        for a in ("RA",*arms):
            if not all((s,a,n) in cells for s in seeds):
                continue
            group = [cells[s,a,n] for s in seeds]
            vals = [r["best_min"] for r in group if r["best_min"] is not None]
            delta = [60*(r["best_min"]-cells[s,"RA",n]["best_min"]) for s,r in zip(seeds,group)
                     if r["best_min"] is not None and cells[s,"RA",n]["best_min"] is not None]
            w,l = sum(d>1e-8 for d in delta),sum(d< -1e-8 for d in delta)
            q = np.quantile(vals,[.25,.5,.75]) if vals else [None]*3
            results.append(dict(n=n,arm=a,solved=len(vals),seeds=len(seeds),q25=q[0],median_min=q[1],q75=q[2],
                feasible_rate=sum(r["feasible"] for r in group)/(len(group)*(n-8)),
                stop_rate=sum(r["stopped"] for r in group)/(len(group)*(n-8)),
                pairs=len(delta),ra_wins=w,ties=len(delta)-w-l,ra_losses=l,
                median_paired_seconds=median(delta) if delta else None,
                sign_p_raw=binomtest(w,w+l).pvalue if w+l else None))
    table(out/"checkpoint.csv",results)
    print("Receipts",sum(r["added"] for r in progress),"of",len(arms)*len(seeds)*56,
          "Pending",sum(r["pending"] for r in progress),"Tables",out)
