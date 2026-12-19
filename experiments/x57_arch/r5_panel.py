"""Twelve paired physics checks, isolated from optimization and qualification."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

from ra_lsbo.x57_energy_stop import DISPATCH_WH, first_crossing, prefix_energy
from . import domain, integration, r3_start, r4

require=domain.mass.require
STAGE="r5panel"
COUNT=12
FOLDER="x57-arch-b-ablation-de23d036b6-n8"
COMMIT="b2d14e18ad9a06513b1355d6f407cd9a0e3bbc33"
SHA="1c4ed1650cfe415c379b00da8e83bfd28f7f2e0e150b82158d7bdb12009da9cb"
SPEC=dict(start_commit=COMMIT,start_bytes=SHA,panel_commit=r3_start.COMMIT,panel_bytes=r3_start.LEDGER,
          diagnostic_only=True,installed_drag=integration.SPEC,dispatch_cap_Wh=DISPATCH_WH,
          sample="all_panel_duals_then_first_8_or_4_rotor_dual_alternating_by_seed",
          gates=dict(min_usable_gain=2,min_shared_usable=3,min_matched=2,
                     min_best_raw_fraction=.97,max_median_utility_ratio=1.05))


def sources(home):
    path=Path(home)/"runs"/FOLDER.rsplit("-n",1)[0]/FOLDER/"calls.jsonl.gz"
    data=path.read_bytes() if path.exists() else subprocess.check_output(
        ["git","-C",str(Path(__file__).resolve().parents[2]),"cat-file","blob",
         COMMIT+":results/"+FOLDER+"/calls.jsonl.gz"])
    require(hashlib.sha256(data).hexdigest()==SHA,"Different N8 source")
    init=list(map(json.loads,gzip.decompress(data).splitlines()))
    old=r3_start.load_panel(home)
    # The power-matching controls cover only the last four panel duals.
    dep={5:4,8:7,11:10,12:10}
    result=[("panel",v,old[dep[v["evaluation"]]-1] if v["evaluation"] in dep else None)
            for v in old if v["candidate"]["discrete"]["prop_layout"]==domain.DUAL]
    require(len(result)==6 and len(init)==48,"Wrong R3 source")
    for j,seed in enumerate(sorted({r["seed"] for r in init})):
        option=[v for v in init if v["seed"]==seed and v["arm"]=="shared" and
                v["candidate"]["discrete"]["prop_layout"]==domain.DUAL and
                v["candidate"]["discrete"]["lift_count"]==(8,4)[j%2]]
        result.append(("shared",min(option,key=lambda r:r["evaluation"]),None))
    require(len(result)==COUNT,"Incomplete pairs")
    return result


def build(p,home):
    points=[]
    slots=[]
    for group,v,dep in sources(home):
        x=v["candidate"]
        require(p.canonical(x)==x and max(p.precheck(x).values())<=0. and
                v["dispatch_cap_Wh"]==DISPATCH_WH,"Changed diagnostic inputs")
        points.append(x)
        slots.append(dict(group=group,original=v["call_id"],dep=dep["call_id"] if dep else None))
    return points,slots


def series(row):
    seg=row["worker_result"]["metrics"].get("mission_solver_segments",[])
    cut=first_crossing(seg,DISPATCH_WH)
    prefix=prefix_energy(seg)[1]
    if cut:
        prefix=prefix[:cut["completed_segments"]]
    return [v["terminal_energy_Wh"] for v in prefix]


def summarize(plan,rows,home):
    require(plan["panel"]==SPEC and len(rows)==COUNT,"Wrong panel")
    pairs=[]
    ratios=[]
    matched_blocks=set()
    for j,((group,old,dep),r) in enumerate(zip(sources(home),rows),1):
        require(r["candidate"]==old["candidate"] and r["evaluation"]==j and r.get("diagnostic_only")
                and r["score"] is None and r["feedback"]["optimization_loss"] is None and
                r["dispatch_cap_Wh"]==DISPATCH_WH and r["candidate_id"]==old["candidate_id"],
                "Panel contamination or input mismatch")
        a,b=series(old),series(r)
        n=min(len(a),len(b))
        f=r["feedback"]
        raw=r["kg_per_kWh"]
        usable=bool(f["usable"])
        utility=raw*(1.+r4.credit(r)) if usable else None
        ref=dep["kg_per_kWh"] if dep and dep["feedback"]["usable"] else None
        if usable and ref:
            ratios.append(utility/ref)
            matched_blocks.add(dep["call_id"])
        pairs.append(dict(i=j,group=group,old_id=old["call_id"],candidate_id=r["candidate_id"],
            rotors=r["candidate"]["discrete"]["lift_count"],paired_stages=n,
            common_prefix_saving_Wh=math.fsum(a[:n])-math.fsum(b[:n]) if n else None,
            old_usable=bool(old["feedback"]["usable"]),usable=usable,outcome=f["outcome"],
            stall_g=f["constraints"].get("stall_speed"),selected=r.get("low_speed",{}).get("selected"),
            terminal_Wh=math.fsum(b) if f["completion"] else None,
            old_kg_per_kWh=old["kg_per_kWh"] if old["feedback"]["usable"] else None,
            kg_per_kWh=raw if usable else None,utility=utility,dep_kg_per_kWh=ref,
            utility_vs_dep=utility/ref if utility and ref else None))
    from statistics import median
    old_n=sum(p["old_usable"] for p in pairs)
    new_n=sum(p["usable"] for p in pairs)
    shared=sum(p["usable"] and p["group"]=="shared" for p in pairs)
    best=max((p["kg_per_kWh"] or 0. for p in pairs),default=0.)
    g=SPEC["gates"]
    checks=dict(gain=new_n-old_n>=g["min_usable_gain"],shared=shared>=g["min_shared_usable"],
                matched=len(matched_blocks)>=g["min_matched"],competitive=best>=g["min_best_raw_fraction"]*r3_start.REFERENCE,
                bounded=bool(ratios) and median(ratios)<=g["max_median_utility_ratio"],
                evidence=all(v["paired_stages"] and v["outcome"] in
                             ("engineering_energy_stop","completed_usable","completed_constraint_violation")
                             for v in pairs))
    return dict(diagnostic_only=True,checkpoint=COUNT,old_usable=old_n,usable=new_n,shared_usable=shared,
                matched=len(ratios),matched_blocks=len(matched_blocks),median_utility_ratio=median(ratios) if ratios else None,
                best_raw=best if new_n else None,checks=checks,review_ready=all(checks.values()),
                autonomous_calls=0,authorize_ablation=False),{"pairs.csv":pairs}
