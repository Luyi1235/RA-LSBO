"""Case B R3 diagnostic flights. Separate from both qualification and BO."""
from pathlib import Path
import gzip
import hashlib
import json
import math
import subprocess

from . import current_feedback, domain, hardware
from ra_lsbo.x57_energy_stop import (CAP_WH, DISPATCH_WH, MISSION_SEGMENTS, first_crossing,
                                     prefix_energy, verified_stop)

require=domain.mass.require
STAGE="r3panel"
COUNT=12
SOURCES={
    "r3":("x57-arch-b-qualify-e47793e112-n12","582a2e44081fa67be5bb6d20cb7c1ff23621c34b",
          "f8bb4a72acbe4dd316371b9cae9d763f3fe2e327527d73570f7479d0563a5923"),
    "light":("x57-arch-b-combined-755cbb66ad-n48","8a938c1773183c8ba2be386555114147265ea507",
             "865ae0842b6f1e7e2cf29b527089979b776e8ed59ba51d26ff054736d4bee14b")}
SPEC=dict(sources=SOURCES,diagnostic_only=True,observe_until_Wh=CAP_WH,accept_at_Wh=DISPATCH_WH,
          reference_load_kg=82.,slope_Wh_kg=25.,slope_mps_kg=.013,reference_blocks=[73,83],
          primary_dual_N=420.,secondary_dual_N=630.,relative_tolerance=.03)


def archive(name,home):
    folder,commit,sha=SOURCES[name]
    path=Path(home)/"runs"/folder.rsplit("-n",1)[0]/folder/"calls.jsonl.gz"
    data=path.read_bytes() if path.exists() else subprocess.check_output(
        ["git","-C",str(Path(__file__).resolve().parents[2]),"cat-file","blob",
         commit+":results/"+folder+"/calls.jsonl.gz"])
    require(hashlib.sha256(data).hexdigest()==sha,"Unexpected "+name+" ledger")
    rows=list(map(json.loads,gzip.decompress(data).splitlines()))
    require([r["evaluation"] for r in rows]==list(range(1,1+(12 if name=="r3" else 48))),
            "Incorrect source sequence")
    return rows


def series(row):
    raw=row["worker_result"]
    segments=raw["metrics"].get("mission_solver_segments",[])
    _,accepted=prefix_energy(segments)
    if row["feedback"]["completion"]:
        require(len(accepted)==len(MISSION_SEGMENTS) and math.isclose(
            math.fsum(x["terminal_energy_Wh"] for x in accepted),raw["metrics"]["terminal_energy_Wh"],
            rel_tol=0.,abs_tol=1e-5),"Missing complete discharge")
    elif row["feedback"]["outcome"]=="engineering_energy_stop":
        require(verified_stop(raw) is not None,"Unverified discharge stop")
    return [s["terminal_energy_Wh"] for s in accepted]


def review(rows):
    """Compare identical prefixes, never invent a cost or stall speed for a cut flight."""
    out=[]
    for j in (0,4,8):
        w,d,l,h=rows[j:j+4]
        require([x["candidate"]["discrete"]["prop_layout"] for x in (w,d,l,h)]==
                [*domain.LAYOUTS,domain.DUAL],"Wrong control block")
        for r in (l,h):
            require(r["dispatch_cap_Wh"]==DISPATCH_WH and len(series(r))==9 and
                    verified_stop(r["worker_result"])["stop_after_segment"]=="Reserve_Cruise",
                    "Unexpected control horizon")
            q=series(r)
            wingtip=series(w)[:9]
            dep=series(d)[:9]
            require(len(dep)==len(wingtip)==9,"Common comparison horizon unavailable")
            delta=[a-b for a,b in zip(q,dep)]
            out.append(dict(i=r["evaluation"],thrust_N=r["hardware_probe"]["total_N"],
                area=r["candidate"]["continuous"]["wing_area"],payload_kg=r["payload_kg"],
                prefix_Wh=sum(q),over_Wh=sum(q)-DISPATCH_WH,minus_dep_Wh=sum(delta),
                active_Wh=sum(delta[:2]),climb_and_cruise_Wh=sum(delta[2:5]),
                other_Wh=sum(delta[5:]),minus_tip_Wh=sum(q)-sum(wingtip)))
    return out


def shortlist(p,rows):
    """Conservative load extrapolation of P0.11, restricted to one preselected hardware family."""
    wings={}
    screen=[]
    for row in rows:
        probe=row["atlas_probe"]
        if probe["variant"]!="light":
            continue
        b=probe["block"]
        r=current_feedback.apply(row)
        f=r["feedback"]
        delta=SPEC["reference_load_kg"]-r["payload_kg"]
        # Payload slopes already include sizing. Applying the same high slopes to
        # *mission* mass is a second, deliberately harsher sensitivity check.
        source=r["candidate"]
        c=source["continuous"].copy()
        require(c.pop("climb_command")==domain.R2_ICA and c["tip_prop_diameter"]==1.72 and
                c["tip_prop_rpm"]==2700. and source["discrete"]["lift_count"]==4 and
                r["hardware_probe"]["total_N"]==SPEC["primary_dual_N"],"Different source hardware")
        c.update(payload_kg=SPEC["reference_load_kg"],lift_total_N=SPEC["primary_dual_N"])
        pt=dict(source,continuous=c)
        task=hardware.case_b_task(p.request(dict(candidate=pt),"screen",0,"shared",b))
        mass=domain.expected(p.base,task)[task["design"]][task["mode"]]["mission_kg"]
        extra_kg=mass-r["mass"]["mission_kg"]-delta
        observed=f["completion"] and r.get("low_speed",{}).get("selected")=="current"
        e=sum(series(r))+delta*SPEC["slope_Wh_kg"] if observed else None
        g=f["constraints"]["stall_speed"]+delta*SPEC["slope_mps_kg"] if observed else None
        e2=e+extra_kg*SPEC["slope_Wh_kg"] if observed else None
        g2=g+extra_kg*SPEC["slope_mps_kg"] if observed else None
        keep=bool(observed and f["usable"] and max(e,e2)<=DISPATCH_WH and max(g,g2)<=0.)
        screen.append(dict(block=b,original_i=r["evaluation"],projected_terminal_Wh=e,
                           projected_stall_g=g,selected=keep,extra_kg=extra_kg,mission_kg=mass,
                           stress_terminal_Wh=e2,stress_stall_g=g2))
        if keep:
            wings[b]=pt
    require(len(screen)==16 and sorted(wings)==SPEC["reference_blocks"],"Changed anchor screen")
    return wings,screen


def build(p,home):
    require(p.revision==domain.R3 and p.case=="B","Expected Case B R3")
    old=archive("r3",home)
    review(old)
    wings,screen=shortlist(p,archive("light",home))
    points=[]
    slots=[]
    def add(x,group,treatment,old_i=None):
        pt=p.space.canonical(p.candidate_class(**x)).to_dict()
        require(pt==x and max(p.precheck(pt).values())<=0.,"Clipped or rejected diagnostic point")
        points.append(pt)
        slots.append(dict(i=len(points),group=group,treatment=treatment,control_i=old_i))
    # One input change per old point. The motor, rotor and nacelle are resized normally.
    for i in (7,11):
        x=old[i-1]["candidate"]
        require(x["continuous"]["tip_prop_diameter"]==1.44 and
                x["continuous"]["tip_prop_rpm"]==2850. and x["continuous"]["lift_total_N"]==420.,
                "Wrong diameter control")
        add(dict(x,continuous=dict(x["continuous"],tip_prop_diameter=1.60)),
            "diameter_"+str(i),"D1.60",i)
    # Same reference tip speed and total main disk area, no preferred layout.
    for b,small in ((73,False),(83,False),(83,True)):
        source=wings[b]
        c=source["continuous"].copy()
        if small:
            c["wing_area"]=11.
        group=str(b)+("_11m2" if small else "")
        for family in domain.LAYOUTS:
            x=dict(c)
            d=dict(source["discrete"],prop_layout=family)
            if family==domain.DEP:
                d["propeller_count"]=4
                x.update(prop_span_spacing=.75,prop_diameter_ratio=1.)
            pt=p.space.canonical(p.candidate_class(x,d)).to_dict()
            add(pt,group,"M420" if family==domain.DUAL else family)
            if small and family==domain.DUAL:
                add(dict(pt,continuous=dict(pt["continuous"],lift_total_N=SPEC["secondary_dual_N"])),group,"M630")
    require(len(points)==COUNT and not any(x==r["candidate"] for x in points for r in old),
            "Unexpected repeated point")
    return points,slots,screen


def summarize(plan,rows,old):
    require(len(plan["slots"])==len(rows)==COUNT and all(r.get("diagnostic_only") and r["score"] is None and
            r["feedback"]["optimization_loss"] is None for r in rows),"Panel leakage")
    original=review(old)
    cells=[]
    effects=[]
    for i,(slot,r) in enumerate(zip(plan["slots"],rows),1):
        require(slot["i"]==r["evaluation"]==i and
                r["candidate"]==plan["rosters"]["0"]["points"][i-1],"Panel mismatch")
        f=r["feedback"]
        g=f["constraints"]
        e=series(r)
        ninth=sum(e[:9]) if len(e)>=9 else None
        total=sum(e) if f["completion"] else None
        if total is not None:
            require(math.isclose(g["usable_energy"],total/DISPATCH_WH-1.,abs_tol=1e-9)
                    and (not f["usable"] or total<=DISPATCH_WH+1.e-6),"Wrong dispatch acceptance")
        m=r["worker_result"]["metrics"]
        cut=first_crossing(m.get("mission_solver_segments",[]),DISPATCH_WH)
        cells.append(dict(slot,layout=r["candidate"]["discrete"]["prop_layout"],
            area=r["candidate"]["continuous"]["wing_area"],kg=r["mass"]["mission_kg"],
            outcome=f["outcome"],usable=f["usable"],low_speed=r.get("low_speed",{}).get(
                "selected","common" if f["completion"] else "incomplete"),
            prefix9_Wh=ninth,first_over_45=cut["stop_after_segment"] if cut else (
                MISSION_SEGMENTS[-1] if total is not None and total>DISPATCH_WH else None),
            terminal_Wh=total,margin_Wh=DISPATCH_WH-total if total is not None else None,
            soc=m.get("final_soc"),stall_g=g["stall_speed"],
            common_g=r.get("low_speed",{}).get("common_g"),stored_Wh=f["objective_Wh"],
            feasible_eta=r["kg_per_kWh"] if f["usable"] else None))
        if slot["control_i"]:
            src=old[slot["control_i"]-1]
            x=src["candidate"]
            require(dict(x,continuous=dict(x["continuous"],tip_prop_diameter=1.60))==r["candidate"],
                    "Confounded diameter comparison")
            effects.append(dict(i=i,source_i=slot["control_i"],old_prefix9_Wh=sum(series(src)),
                new_prefix9_Wh=ninth,delta_prefix9_Wh=ninth-sum(series(src)) if ninth is not None else None,
                delta_mass_kg=r["mass"]["mission_kg"]-src["mass"]["mission_kg"]))
    # The stronger R3 DEP is a fixed absolute reference, independent of this
    # panel. A weak or infeasible paired control cannot imply competitiveness.
    reference=max(r["kg_per_kWh"] for r in old if r["feedback"]["usable"] and
                  r["payload_kg"]==SPEC["reference_load_kg"] and
                  r["candidate"]["discrete"]["prop_layout"]==domain.DEP)
    pairs=[]
    for group in ("73","83","83_11m2"):
        v={c["treatment"]:c for c in cells if c["group"]==group}
        dep=v[domain.DEP]["feasible_eta"]
        for arm in ("M420","M630"):
            if arm not in v:
                continue
            dual=v[arm]["feasible_eta"]
            diff=100.*(dual/dep-1.) if dual and dep else None
            pairs.append(dict(group=group,dual=arm,tip_eta=v[domain.TIP]["feasible_eta"],dep_eta=dep,
                dual_eta=dual,gap_pct=diff,current=v[arm]["low_speed"]=="current",
                vs_r3_best_dep_pct=100.*(dual/reference-1.) if dual else None,
                within_3pct=diff>=-100.*SPEC["relative_tolerance"] if diff is not None else None))
    changes=[]
    # Never pool two different command/area treatments into one effect.
    for j,k in ((6,9),(7,10),(8,11),(11,12)):
        before,after=cells[j-1],cells[k-1]
        key="lift_total_N" if j==11 else "wing_area"
        a,b=(rows[n-1]["candidate"] for n in (j,k))
        require(dict(a,continuous=dict(a["continuous"],**{key:b["continuous"][key]}))==b,
                "Confounded treatment")
        def delta(field):
            if before[field] is None or after[field] is None:
                return None
            return after[field]-before[field]
        changes.append(dict(control=j,changed=k,variable=key,layout=before["layout"],
                            delta_kg=delta("kg"),delta_terminal_Wh=delta("terminal_Wh"),
                            delta_stall_g=delta("stall_g"),delta_eta=delta("feasible_eta"),
                            low_speed_before=before["low_speed"],low_speed_after=after["low_speed"],
                            usable_before=before["usable"],usable_after=after["usable"]))
    return dict(diagnostic_only=True,accept_at_Wh=DISPATCH_WH,observe_until_Wh=CAP_WH,
                reference_dep_eta=reference,changes=changes,
                paired=pairs,diameter_effects=effects,usable=sum(x["usable"] for x in cells),
                full=sum(bool(r["feedback"]["completion"]) for r in rows)), {
                "panel.csv":cells,"pairs.csv":pairs,"diameter.csv":effects,"previous_prefix.csv":original,
                "load_screen.csv":plan["load_screen"],"changes.csv":changes}
