"""Case B 2 x 2 risk-sharing diagnostic, with two archived and two new arms."""
import sys
from pathlib import Path
ENTRY = Path(__file__).resolve()
sys.path.insert(0,str(ENTRY.parents[2]))
from experiments.x57_case_b_ablation import run as prev
from experiments.x57_case_b_formal.model import SEEDS, END, INITIAL, DIRECT, NODES, Problem, require
from experiments.x57_case_b_sharing.adapter import ARMS, Arm, ENGINEERING, STRICT, MARGINS
from statistics import mean, median
import argparse
import csv
import gzip
import json
import hashlib

runner, base, results = prev.runner, prev.base, prev.results
A2 = "no_cross_branch"
SOURCE = "be2d8c82d86e36e123577b117f45f7dd51a4a0e8"
A2_HASH = "a9bacd5c29dcc0bcecb4437d6c2d4e46a92171f267e529b789273a05dec14003"
TOTAL = len(SEEDS)*len(ARMS)*(END-INITIAL)
# Positive values favor enabling the specified sharing channel.
CONTRASTS = {
    "all_vs_local": (DIRECT, STRICT),
    "energy_completion_given_margins": (DIRECT, A2),
    "energy_completion_without_margins": (ENGINEERING, STRICT),
    "margins_given_energy_completion": (DIRECT, ENGINEERING),
    "margins_without_energy_completion": (A2, STRICT),
}


def archived_a2(reference):
    path = ENTRY.with_name("a2.csv")
    content = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(content).hexdigest()==A2_HASH, "Changed A2 reference")
    data = {}
    for row in csv.DictReader(content.decode().splitlines()):
        for k in ("seed","n","feasible","initial_feasible","first_feasible","energy_stops",
                  "stalled","quarantined","best_at","first_target"):
            row[k] = int(row[k]) if row[k] else None
        for k in ("best_kg_per_kWh","payload_kg","energy_Wh"):
            row[k] = float(row[k]) if row[k] else None
        s,n = row["seed"],row["n"]
        count = sum(r["feedback"]["usable"] for r in reference[s][:INITIAL])
        require(row["arm"]==A2 and count==row["initial_feasible"],"Wrong A2 reference")
        data[s,n] = row
    require(set(data)=={(s,n) for s in SEEDS for n in NODES},"A2 coverage")
    return data


def contrasts(records,end):
    table = {(r["n"],r["seed"],r["arm"]):r for r in records}
    pairs, stats = [], []
    for n in NODES:
        if n>end:
            continue
        for label,(a,b) in CONTRASTS.items():
            group = []
            for s in SEEDS:
                u,v = table[n,s,a],table[n,s,b]
                require(u["initial_feasible"]==v["initial_feasible"],"Unmatched initialization")
                x,y = u["best_kg_per_kWh"],v["best_kg_per_kWh"]
                common = x is not None and y is not None
                delta = x-y if common else None
                cold = u["initial_feasible"]==0
                def gain(k):
                    return (v[k] or n+1)-(u[k] or n+1)
                group.append(dict(n=n,contrast=label,seed=s,enabled=a,disabled=b,
                                  enabled_best=x,disabled_best=y,delta=delta,
                                  gain_pct=100*delta/y if common else None,
                                  target_gain=gain("first_target"),
                                  cold_gain=gain("first_feasible") if cold else None))
            pairs.extend(group)
            def avg(field,fn=mean):
                vals = [r[field] for r in group if r[field] is not None]
                return fn(vals) if vals else None
            ds = [r["delta"] for r in group if r["delta"] is not None]
            stats.append(dict(n=n,contrast=label,paired=len(ds),
                              enabled_feasible=sum(r["enabled_best"] is not None for r in group),
                              disabled_feasible=sum(r["disabled_best"] is not None for r in group),
                              wins=sum(d>1e-12 for d in ds),losses=sum(d< -1e-12 for d in ds),
                              ties=sum(abs(d)<=1e-12 for d in ds),mean_delta=avg("delta"),
                              median_delta=avg("delta",median),mean_gain_pct=avg("gain_pct"),
                              mean_target_gain=avg("target_gain"),mean_cold_gain=avg("cold_gain")))
    return pairs,stats


class Campaign(prev.Campaign):
    entry, arms, expected_calls, label = ENTRY, ARMS, TOTAL, "CASE_B_SHARING"

    def export_stage(self,end):
        base.verify_base()
        folder = self.out/(self.out.name+f"-n{end}")
        folder.mkdir(exist_ok=True)
        runner.pin(folder/"plan.json",self.plan)
        files = [folder/"plan.json"]
        records = []
        for seed in SEEDS:
            for n in NODES:
                if n<=end:
                    records.extend([prev.summary(self.reference[seed][:n],seed,DIRECT),self.original[seed,n]])
            for arm in ARMS:
                rows = list(self.initial[seed])
                path = folder/f"calls_{seed}_{arm}.jsonl.gz"
                files.append(path)
                with gzip.GzipFile(str(path),"wb",mtime=0) as stream:
                    for i in range(INITIAL+1,end+1):
                        task = self.tasks/str(seed)/arm/f"{i:03d}"
                        row = results.verify(task,self.p,self.plan,seed,arm,i)
                        trace = row["proposal"]["risk_audit"]
                        require(trace["variant"]==arm and trace["branch_only"]==(arm==STRICT),
                                "Wrong sharing flags")
                        d = row["candidate"]["discrete"]
                        same = [r["feedback"] for r in rows if r["candidate"]["discrete"]==d
                                and r["feedback"]["completion"] is True]
                        counts = {k:sum(f["constraints"].get(k) is not None for f in same) for k in MARGINS}
                        require(trace["local_margin_counts"]==counts,"Training support mismatch")
                        rows.append(row)
                        stream.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
                require(len({r["candidate_id"] for r in rows})==end,"Duplicate candidate")
                records.extend(prev.summary(rows[:n],seed,arm) for n in NODES if n<=end)
        count = len(SEEDS)*len(ARMS)*(end-INITIAL)
        claims = [f for f in self.tasks.glob("*/*/*/started.json") if int(f.parent.name)<=end]
        require(count==len(claims),"Unaccounted evaluation")
        pairs,stats = contrasts(records,end)
        for name,values in (("checkpoints",records),("paired",pairs),("comparison",stats)):
            path = folder/(name+".csv")
            results.table(path,values)
            files.append(path)
        base.write(folder/"report.json",dict(checkpoint=end,new_calls=count,shared_calls_reused=48,
                   direct_source=prev.REF,a2_source=SOURCE,development_only=True,comparison=stats))
        files.append(folder/"report.json")
        print("VERIFIED_CASE_B_SHARING_CHECKPOINT",end,count,flush=True)
        self.pending[end] = (folder,files)
        self.flush_uploads()


def main():
    from experiments.x57_five_method_paper.durable import locked
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=12,choices=range(1,13))
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    code = base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    out = runner.HOME/"runs"/("x57-case-b-sharing-"+code[:10])
    out.mkdir(parents=True,exist_ok=True)
    with locked(runner.HOME/".x57-formal320.lock"):
        base.verify_base()
        p = Problem(base.PHYSICAL,out/"unused")
        reference,_ = prev.references(p)
        a2 = archived_a2(reference)
        plan = dict(code=code,reference=prev.REF,a2_source=SOURCE,arms=ARMS,seeds=SEEDS,
                    total_budget=END,initial=INITIAL,workers=args.workers,new_calls=TOTAL,
                    checkpoints=NODES,primary=64,secondary_kg_per_kWh=prev.TARGET,
                    contrasts=CONTRASTS,development_only=True,local_margins=MARGINS,
                    local_fit="0: neutral; cold or 1-2: boundary; performance >=3: native")
        runner.pin(out/"plan.json",plan)
        runner.TOTAL = TOTAL
        print("Case B sharing",out,flush=True)
        Campaign(out,plan,p).execute(reference,a2,args.prepare_only)


if __name__=="__main__":
    if sys.argv[1:2]==["--service"]:
        prev.serve(Arm)
    else:
        main()
