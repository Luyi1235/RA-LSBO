"""R3 shared initialization and independent checks. No diagnostic row enters BO."""
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
from itertools import accumulate
import subprocess

from . import domain, r3_panel, speed_review
from ra_lsbo.x57_energy_stop import DISPATCH_WH, first_crossing

require=domain.mass.require
PANEL="x57-arch-b-r3panel-801eb27792-n12"
COMMIT="e54c7661dc316b83b8fafff485ba6cb13656b3a1"
LEDGER="b7e004b4f1587897a14aeea82334d60c4f55539bef73a4215594e884952a9693"
# Fixed external reference for reporting only. Never fed to selection or initialization.
REFERENCE=1.8191346437603153
SPEC=dict(panel=PANEL,commit=COMMIT,sha256=LEDGER,reference_eta=REFERENCE,
          fractions=list(speed_review.FRACTIONS),span_spacing=.75,shared_only=48,
          autonomous_calls=1344,preview_calls=0)


def roster(p,seed,index):
    """Align total main disk area and rotational tip speed for the first three only, before simulation."""
    require(p.revision==domain.R3 and p.case=="B","R3 only")
    points=domain.paired_roster(p,seed,index)
    config=p.config["geometry"]
    diameter,rpm=config["reference_diameter_m"],config["reference_rpm"]
    for x in points[:3]:
        if x["discrete"]["prop_layout"]==domain.DEP:
            x["continuous"].update(prop_diameter_ratio=1.,prop_span_spacing=SPEC["span_spacing"])
        else:
            x["continuous"].update(tip_prop_diameter=diameter,tip_prop_rpm=rpm)
        g=domain.layout(x,config,domain.R3)[0]
        require(p.canonical(x)==x and max(p.precheck(x).values())<=0. and
                math.isclose(g["diameter_m"]**2*g["count"],2*diameter**2) and
                math.isclose(g["diameter_m"]*g["rpm"],diameter*rpm),"Invalid matched reference")
    return points


def load_panel(home):
    path=Path(home)/"runs"/PANEL.rsplit("-n",1)[0]/PANEL/"calls.jsonl.gz"
    data=path.read_bytes() if path.exists() else subprocess.check_output(
        ["git","-C",str(Path(__file__).resolve().parents[2]),"cat-file","blob",
         COMMIT+":results/"+PANEL+"/calls.jsonl.gz"])
    require(hashlib.sha256(data).hexdigest()==LEDGER,"Unexpected R3 panel")
    return list(map(json.loads,gzip.decompress(data).splitlines()))


def evidence(p,plan,home):
    """Verify original 45 kWh panel labels, then audit observability at the active budget.

    Exclude measurements after a would-be stop, including last-leg over-budget
    flights from the hardware check. This does not change their published outcomes.
    """
    rows=load_panel(home)
    require(plan["shared_start"]==SPEC and plan["revision"]==domain.R3 and
            plan["dispatch_cap_Wh"]==p.dispatch_cap_Wh and plan["case"]=="B","Changed R3 protocol")
    cap=plan["dispatch_cap_Wh"]
    require([r["evaluation"] for r in rows]==list(range(1,13)),"Missing panel rows")
    formal_ids={p.space.key(p.candidate_class(**x)) for v in plan["rosters"].values() for x in v["points"]}
    require(len(formal_ids)==SPEC["shared_only"] and not formal_ids.intersection(
            r["candidate_id"] for r in rows),"Duplicates or overlap with diagnostic panel")
    usable_for_audit=[]
    grids=[]
    for r in rows:
        x=r["candidate"]
        f=r["feedback"]
        m=r["worker_result"]["metrics"]
        require(r["diagnostic_only"] and r["score"] is None and f["optimization_loss"] is None
                and f["completion"] and r["payload_kg"]==82. and
                r["candidate_id"]==p.space.key(p.candidate_class(**x)),"Invalid independent receipt")
        terminal=math.fsum(r3_panel.series(r))
        require(math.isclose(f["constraints"]["usable_energy"],terminal/DISPATCH_WH-1,abs_tol=1e-9)
                and f["usable"]==all(g<=0 for g in f["constraints"].values())
                and math.isclose(r["kg_per_kWh"],82000./f["objective_Wh"]),"Panel feedback mismatch")
        if x["discrete"]["prop_layout"]==domain.DUAL:
            by_grid={q["grid"]:q["current"]["stall_mps"] for q in m["shadow_current"]["grids"]}
            require(r["low_speed"]["selected"]=="current" and
                    math.isclose(by_grid[48]-31.4,f["constraints"]["stall_speed"],abs_tol=1e-9),
                    "Lost official grid")
            grids.append(dict(i=r["evaluation"],v40=by_grid[40],v48=by_grid[48],v56=by_grid[56],
                              sign_change=min(by_grid.values())<=31.4<max(by_grid.values())))
        if terminal<=cap and not first_crossing(m["mission_solver_segments"],cap):
            usable_for_audit.append(r["evaluation"])
    low,high=rows[10:12]
    a,b=low["candidate"],high["candidate"]
    require({11,12}<=set(usable_for_audit) and a["discrete"]["prop_layout"]==domain.DUAL
            and a["continuous"]["lift_total_N"]==420. and
            dict(a,continuous=dict(a["continuous"],lift_total_N=630.))==b,
            "Missing thrust contrast at the standard horizon")
    require(math.isclose(max(r["kg_per_kWh"] for r in rows if r["feedback"]["usable"]),REFERENCE),
            "Wrong reporting reference")
    return dict(panel_commit=COMMIT,within_energy=usable_for_audit,paired_current=[11,12],
                diagnostic_rows_in_bo=0,grids=grids)


def inspect_start(plan,rows,previews,audit):
    """Require observability in new, independent starts. No ranking or success gate."""
    require(len(rows)==48 and len(previews)==24 and
            {(q["seed"],q["arm"]) for q in previews}==
            {(s,a) for s in plan["seeds"] for a in plan["arms"]},"Missing shared starts or previews")
    profile=[]
    observed=set()
    for s in plan["seeds"]:
        group=[r for r in rows if r["seed"]==s]
        require([r["evaluation"] for r in group]==list(range(1,9)) and
                [r["candidate"] for r in group]==plan["rosters"][str(s)]["points"] and
                all(r["arm"]=="shared" and not r.get("diagnostic_only") and "replayed_from" not in r
                    and r["dispatch_cap_Wh"]==plan["dispatch_cap_Wh"] for r in group),"Contaminated initialization")
        counts={}
        for r in group:
            family=r["candidate"]["discrete"]["prop_layout"]
            f=r["feedback"]
            if f["completion"] and not f.get("stall_quarantine") and (
                    family!=domain.DUAL or r.get("low_speed",{}).get("selected")=="current"):
                observed.add(family)
            if f["usable"]:
                counts[family]=counts.get(family,0)+1
        profile.append(dict(seed=s,completed=sum(bool(r["feedback"]["completion"]) for r in group),
                            usable=sum(counts.values()),tip=counts.get(domain.TIP,0),dep=counts.get(domain.DEP,0),
                            dual=counts.get(domain.DUAL,0),energy_stops=sum(
                                r["feedback"]["outcome"]=="engineering_energy_stop" for r in group),
                            different_first_proposals=len({q["candidate_id"] for q in previews if q["seed"]==s})))
    ready=observed==set(domain.LAYOUTS) and audit["paired_current"]==[11,12]
    return dict(checkpoint=8,initial_only=True,autonomous_evaluations=0,observed=sorted(observed),
                instrumentation_ready=ready,profile=profile,panel_audit=audit,preview_count=len(previews))


def speed(rows,n):
    """Read-only paired report after selection, including censored trajectories."""
    traces={}
    for seed in sorted({r["seed"] for r in rows}):
        for arm in speed_review.ARMS:
            group=sorted((r for r in rows if r["seed"]==seed and r["arm"] in ("shared",arm)),
                         key=lambda r:r["evaluation"])
            require([r["evaluation"] for r in group]==list(range(1,n+1)),"Invalid speed trajectory")
            traces[seed,arm]=dict(values=[r["score"] if r["feedback"]["usable"] else 0. for r in group],
                indices=[r["candidate_id"] for r in group],
                minutes=[(datetime.fromisoformat(r["finished_at_utc"])-
                          datetime.fromisoformat(r["started_at_utc"])).total_seconds()/60 for r in group])
    report=speed_review.summarize(traces,REFERENCE)
    # A zero before the first feasible result is only a reporting convention.
    # This discrete area divided by the number of autonomous steps uses
    # exactly the same right-endpoint convention as the offline bank.
    for arm,summary in report["arms"].items():
        curves=[list(accumulate(traces[seed,arm]["values"],max))[8:] for seed in report["seeds"]]
        summary["autonomous_steps_without_incumbent"]=[curve.count(0.) for curve in curves]
        summary["mean_best_kg_per_kWh_9_to_n"]=[math.fsum(curve)/len(curve) for curve in curves]
    return report
