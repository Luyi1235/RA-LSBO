"""Validate all settlements and retain each seed, including failed and censored runs."""
import csv
import gzip
import json
import os
from pathlib import Path
from statistics import mean, median
import uuid

from experiments.x57_case_c_payload import run as base
from experiments.x57_case_b_transport.run import validate
from ra_lsbo.x57_cold_worker import sha256
from .model import ARMS, DIRECT, SEEDS, END, INITIAL, NODES, TOTAL, expected, record, require


def summarize(rows,seed,arm):
    feasible = [r for r in rows if r["feedback"]["usable"]]
    target = next((r["evaluation"] for r in feasible if r["kg_per_kWh"]>=1.25),None)
    best = max(feasible,key=lambda r:r["kg_per_kWh"],default={})
    return dict(seed=seed,arm=arm,n=len(rows),feasible=len(feasible),first_target=target,
                initial_feasible=sum(r["evaluation"]<=INITIAL for r in feasible),
                first_feasible=feasible[0]["evaluation"] if feasible else None,
                energy_stops=sum(r["feedback"]["outcome"]=="engineering_energy_stop" for r in rows),
                stalled=sum((r["feedback"]["constraints"].get("stall_speed") or 0)>0 for r in rows),
                quarantined=sum(bool(r["feedback"].get("stall_quarantine")) for r in rows),
                best_kg_per_kWh=best.get("kg_per_kWh"),payload_kg=best.get("payload_kg"),
                energy_Wh=best.get("feedback",{}).get("objective_Wh"),
                best_at=best.get("evaluation"),candidate_id=best.get("candidate_id"))


def table(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pairs(summary):
    results=[]
    for n in sorted({r["n"] for r in summary}):
        current={(r["arm"],r["seed"]):r["best_kg_per_kWh"] for r in summary if r["n"]==n}
        for arm in ARMS[1:]:
            valid=[(current[DIRECT,s],current[arm,s]) for s in SEEDS if
                   current[DIRECT,s] is not None and current[arm,s] is not None]
            differences=[a-b for a,b in valid]
            direct_only=sum(current[DIRECT,s] is not None and current[arm,s] is None for s in SEEDS)
            control_only=sum(current[DIRECT,s] is None and current[arm,s] is not None for s in SEEDS)
            results.append(dict(n=n,control=arm,paired=len(valid),unpaired=len(SEEDS)-len(valid),
                                only_direct_feasible=direct_only,only_control_feasible=control_only,
                                neither_feasible=len(SEEDS)-len(valid)-direct_only-control_only,
                                wins=sum(x>1e-12 for x in differences),
                                losses=sum(x< -1e-12 for x in differences),
                                ties=sum(abs(x)<=1e-12 for x in differences),
                                mean_delta=mean(differences) if valid else None,
                                median_delta=median(differences) if valid else None,
                                mean_improvement_pct=mean(100*(a/b-1) for a,b in valid) if valid else None))
    return results


def verify(folder,problem,plan,seed,arm,pos):
    proposal=base.read(folder/"selection.json")
    t=problem.request(proposal,plan["code"],seed,arm,pos)
    require(t==base.read(folder/"request.json"),"Request mismatch "+str(folder))
    audit, start, raw = [base.read(folder/(k+".json")) for k in ("mass","started","response")]
    require(audit["response_sha256"]==sha256(folder/"response.json") and
            start["request_hash"]==base.digest(t),"Evidence mismatch "+str(folder))
    settled=validate(t,raw,audit,problem.required_constraints,expected(problem.base,t)[t["design"]])
    settled.update(start=start["start"],finish=audit["finish"],pid=start["pid"])
    row=record(t,proposal,settled,raw,folder)
    row["response_sha256"]=audit["response_sha256"]
    require(row==base.read(folder/"row.json") and settled==base.read(folder/"settled.json"),
            "Ledger mismatch "+str(folder))
    if arm=="shared":
        require(row["candidate"]==plan["rosters"][str(seed)]["points"][pos-1],"Shared roster mismatch")
    row["segment_mass_audit"]=audit["segments"]
    return row


def export(campaign,plan,problem,end,out):
    root=campaign/"tasks"
    total=len(SEEDS)*(INITIAL+len(ARMS)*(end-INITIAL))
    claims=[p for p in root.glob("*/*/*/started.json") if end==END or int(p.parent.name)<=end]
    require(len(claims)==total,"Unaccounted calls")
    events, summary, history=[],[],[]
    for seed in SEEDS:
        # Store shared calls once, then join them into each optimizer history.
        shared=[]
        for arm in ("shared",*ARMS):
            rows=list(shared)
            numbers=range(1,INITIAL+1) if arm=="shared" else range(INITIAL+1,end+1)
            with gzip.GzipFile(filename=str(out/f"calls_{seed}_{arm}.jsonl.gz"),mode="wb",mtime=0) as stream:
                for i in numbers:
                    folder=root/str(seed)/arm/f"{i:03d}"
                    r=verify(folder,problem,plan,seed,arm,i)
                    stream.write((json.dumps(r,sort_keys=True,allow_nan=False)+"\n").encode())
                    events.extend([(r["started_at_utc"],1),(r["finished_at_utc"],-1)])
                    rows.append(r)
            if arm=="shared":
                shared=rows
                continue
            require(len({r["candidate_id"] for r in rows})==end,"Repeated proposal in "+arm)
            for n in NODES:
                if n>end:
                    continue
                summary.append(summarize(rows[:n],seed,arm))
            best=None
            for r in rows:
                f=r["feedback"]
                if f["usable"] and (best is None or r["kg_per_kWh"]>best):
                    best=r["kg_per_kWh"]
                history.append(dict(seed=seed,arm=arm,evaluation=r["evaluation"],source=r["task_id"],
                                    candidate_id=r["candidate_id"],outcome=f["outcome"],usable=f["usable"],
                                    kg_per_kWh=r["kg_per_kWh"],best_kg_per_kWh=best,
                                    payload_kg=r["payload_kg"],stored_Wh=f["objective_Wh"],
                                    mission_kg=r["mass"]["mission_kg"],wing_kg=r["mass"]["wing_kg"],
                                    layout=r["candidate"]["discrete"]["prop_layout"],
                                    stall_g=f["constraints"]["stall_speed"],
                                    energy_g=f["constraints"]["usable_energy"]))
    peak=active=0
    for _,delta in sorted(events):
        active+=delta
        peak=max(peak,active)
    require(active==0 and 0<peak<=plan["workers"] and len(events)==2*total,"Check physical concurrency")
    comparison=pairs(summary)
    table(out/"trajectories.csv",history)
    table(out/"checkpoints.csv",summary)
    table(out/"paired.csv",comparison)
    base.write(out/"report.json",dict(code=plan["code"],status="complete" if end==END else "checkpoint",checkpoint=end,calls=total,
                peak_physical_workers=peak,shared_calls=len(SEEDS)*INITIAL,
                checkpoints=summary,paired=comparison))


def publish(out,code):
    git=base.git
    env=dict(os.environ,GIT_INDEX_FILE=str(out/("index-"+uuid.uuid4().hex)))
    git("read-tree",code,env=env)
    paths=[out/s for s in ("plan.json","report.json","trajectories.csv","checkpoints.csv","paired.csv")]
    paths.extend(out/f"calls_{s}_{a}.jsonl.gz" for s in SEEDS for a in ("shared",*ARMS))
    sums=out/"SHA256SUMS.txt"
    sums.write_bytes("".join(f"{sha256(p)}  {p.name}\n" for p in paths).encode())
    for path in paths+[sums]:
        require(path.stat().st_size<95*1024*1024,"Oversize archive "+path.name)
        blob=git("hash-object","-w","--stdin",data=path.read_bytes())
        git("update-index","--add","--cacheinfo","100644",blob,f"results/{out.name}/{path.name}",env=env)
    tree=git("write-tree",env=env)
    receipt=out/"commit.json"
    if not receipt.exists():
        sha=git("commit-tree",tree,"-p",code,"-m","Archive "+out.name)
        base.write(receipt,dict(tree=tree,sha=sha))
    saved=base.read(receipt)
    require(saved["tree"]==tree,"Archive changed after commit")
    branch="refs/heads/results/"+out.name
    git("push","origin",saved["sha"]+":"+branch)
    require(git("ls-remote","origin",branch).split()[0]==saved["sha"],"Remote SHA mismatch")
    print("PUBLISHED",branch,saved["sha"],flush=True)
