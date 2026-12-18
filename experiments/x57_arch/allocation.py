"""Case B development diagnostic. Keep the official P0.1 mission and constraint intact."""
from copy import deepcopy
import math
from types import FunctionType, SimpleNamespace
import traceback
import numpy as np
from .domain import DUAL, mass

require=mass.require
GRIDS=(48,40,56)
AREAS=(10.25,10.75,11.25,11.75)
COUNTS=(4,8,12)
REFERENCE="ef586545cd4b835b15670d9ba5042aff8f74738bc5431a7cf6b5547f4ada9d77"
PARENT="a7f546c2f1244e1c21899c4f84c3b5ffe04d7e51"
SPEC=dict(source=PARENT,anchor=REFERENCE,areas_m2=AREAS,counts=COUNTS,grids=GRIDS,
          shadow="DER group mean RPM proportion, scaled below both design speeds and P0.1 selected electrical power",
          official="P0.1 common design RPM fraction",limit_mps=31.4)


def matrix(p,anchor):
    require(p.case=="B" and anchor["discrete"]["prop_layout"]==DUAL,"Case B dual probe only")
    points=[]
    for area in AREAS:
        for count in COUNTS:
            point=deepcopy(anchor)
            point["continuous"]["wing_area"]=area
            point["discrete"]["lift_count"]=count
            req=p.request(dict(candidate=point),"probe",0,"shared",len(points)+1)
            if area==10.25 and count==8:
                require(req["candidate_id"]==REFERENCE,"P0.1 task 006 differs")
            points.append(point)
    return points


def fractions(props,seed):
    """Preserve the actual DER group speed ratio while scaling both speeds together."""
    by_group={False:[],True:[]}
    for p in props:
        w=float(np.mean(seed.energy.converters[p.rotor.tag].omega))
        design=float(p.rotor.cruise.design_angular_velocity)
        require(0<w and 0<design and math.isfinite(w+design),"Invalid DER RPM")
        by_group[p.tag.startswith("lift_prop_")].append(w/design)
    require(len(by_group[False])==2 and len(by_group[True]) in COUNTS,"Missing propulsors")
    means=[float(np.mean(x)) for x in by_group.values()]
    return tuple(v/max(means) for v in means)


def operating_model(candidate,evaluator,diag,settings,cap,*,der_weights=True):
    from problems.x57 import simplified_powered_lift as lift
    from problems.x57.powered_lift_probe import flight_conditions,drive_power
    from RCAIDE.Library.Methods.Powertrain.Converters.Rotor.compute_rotor_performance import compute_rotor_performance
    network=evaluator._network(deepcopy(candidate.vehicle_configurations.base))
    props=list(network.propulsors)
    bus=next(iter(network.busses.values()))
    hotel=float(bus.avionics.power_draw)+float(bus.payload.power_draw)
    first=next(iter(candidate.results.base.segments.values()))
    require(first.tag=="DER","Missing DER reference")
    seed=first.conditions
    factors=fractions(props,seed) if der_weights else None
    soc=float(diag["minimum_recorded_soc"])
    require(0<soc<=1 and 0<cap<=float(diag["maximum_terminal_power_W"]),"Wrong electrical envelope")

    def trial_pair(main,aux):
        c=flight_conditions(seed,lift.SCREEN_SPEED_MPS,settings["reference_alpha_deg"])
        for p in props:
            rot=c.energy.converters[p.rotor.tag]
            ratio=aux if p.tag.startswith("lift_prop_") else main
            rot.omega=np.array([[float(p.rotor.cruise.design_angular_velocity)*ratio]])
            rot.throttle=np.ones((1,1))
            rot.design_flag=False
            rot.commanded_thrust_vector_angle=np.zeros((1,1))
            compute_rotor_performance(p.rotor,c)
            if float(np.asarray(rot.power).reshape(-1)[0])<0:
                return dict(electrical=dict(within_reference_envelope=False,reason="windmilling_not_credited"))
        return dict(conditions=c,electrical=drive_power(props,c,soc,hotel))

    return trial_pair,props,factors


def grouped_point(candidate,evaluator,diag,settings,cap):
    from problems.x57 import simplified_powered_lift as lift
    pair,_,factors=operating_model(candidate,evaluator,diag,settings,cap)
    def trial(scale):
        return pair(scale*factors[0],scale*factors[1])
    point,trials=lift.choose_operating_point(trial,cap)
    return point,trials,factors


def compact(report,factors):
    if not report.get("applied"):
        return dict(available=False)
    e=report["electrical"]
    aux=sum(r["esc_input_W"] for r in e["components"] if r["tag"].startswith("lift_prop_"))
    paired=report["paired"]
    return dict(available=True,terminal_W=e["terminal_power_W"],aux_W=aux,
                main_fraction=factors[0]*report["rpm_ratio"],aux_fraction=factors[1]*report["rpm_ratio"],
                delta_cl=report["delta_cl"],stall_mps=report["equivalent_stall_speed_mps"],
                cl_off=paired["off"]["wing_CL"],cl_on=paired["on"]["wing_CL"])


def grid_runner(native,candidate,evaluator,diag,settings,official,point):
    cap=float(official["electrical"]["terminal_power_W"])
    # Inject a fixed operating point only in a private copy of the calculation function.
    # Keep the original VLM, the original nominal hardware, dry CL and dry stall speed.
    def frozen_point(evaluate,power_limit_W):
        require(cap<=power_limit_W,"Invalid power cap")
        return deepcopy(point),[]
    other=FunctionType(native.__code__,dict(native.__globals__,choose_operating_point=frozen_point))
    def run(fn,n,chord=None):
        proxy=SimpleNamespace(vehicle_configurations=candidate.vehicle_configurations,
             results=candidate.results,analyses=candidate.analyses,
             summary=SimpleNamespace(cl_max_3d=official["dry_clmax"],stall_speed=official["dry_stall_speed_mps"]))
        report={}
        local = dict(settings,spanwise_panels=n)
        if chord is not None:
            local["chordwise_panels"] = chord
        fn(proxy,evaluator,diag,local,report)
        return report
    return run,other


def compare(native,candidate,evaluator,diag,settings,official):
    """Reuse the native wake-on/off VLM and lift conversion with a private summary."""
    if not official.get("applied"):
        return dict(status="no_official_powered_point",grids=[])
    cap=float(official["electrical"]["terminal_power_W"])
    point,trials,weights=grouped_point(candidate,evaluator,diag,settings,cap)
    result=dict(status="ok" if point else "no_grouped_powered_point",cap_W=cap,
                trials=trials,group_weights=weights,grids=[])
    if point:
        require(point["electrical"]["within_reference_envelope"] and
                0<point["electrical"]["terminal_power_W"]<=cap,"Shadow point exceeds P0.1 budget")
    run,other=grid_runner(native,candidate,evaluator,diag,settings,official,point)
    require(settings["spanwise_panels"]==48 and settings["chordwise_panels"]==5,"Unexpected nominal grid")
    for n in GRIDS:
        old=official if n==48 else run(native,n)
        grouped=run(other,n) if point else {}
        result["grids"].append(dict(grid=n,common=compact(old,(1.,1.)),grouped=compact(grouped,weights)))
    return result


def install():
    from problems.x57 import simplified_powered_lift as lift
    native=lift.calculate
    def calculate(candidate,evaluator,diag,settings,report):
        native(candidate,evaluator,diag,settings,report)
        unchanged=(candidate.summary.stall_speed,candidate.summary.cl_max_3d)
        try:
            diag["shadow_allocation"]=compare(native,candidate,evaluator,diag,settings,report)
        except Exception as exc:
            traceback.print_exc()
            diag["shadow_allocation"]=dict(status="error",reason=str(exc),grids=[])
        require(unchanged==(candidate.summary.stall_speed,candidate.summary.cl_max_3d),"Official stall changed")
    lift.calculate=calculate


def decision(grids,mode,expected=GRIDS):
    if len(grids)!=len(expected) or {r["grid"] for r in grids}!=set(expected):
        return "unobserved"
    signs=[]
    for r in grids:
        v=r[mode]
        if not v.get("available"):
            return "unobserved"
        if abs(v["delta_cl"])>1 or max(abs(v["cl_off"]),abs(v["cl_on"]))>5 or not (
                0<v["stall_mps"]<math.inf and math.isfinite(v["cl_on"]+v["cl_off"]+v["delta_cl"])):
            return "quarantined"
        signs.append(v["stall_mps"]<=SPEC["limit_mps"])
    return "pass" if all(signs) else "fail" if not any(signs) else "grid_sensitive"


def summarize(rows):
    from ra_lsbo.x57_cold_sampling import violations
    from ra_lsbo.risk_core.observations import finite
    data,grid_rows=[],[]
    for r in rows:
        d,c=r["candidate"]["discrete"],r["candidate"]["continuous"]
        m=r["worker_result"]["metrics"]
        f=r["feedback"]
        a=m.get("shadow_allocation",{})
        grids=a.get("grids",[])
        n=r["evaluation"]
        for g in grids:
            for mode in ("common","grouped"):
                pt=g[mode]
                grid_rows.append(dict(i=n,grid=g["grid"],mode=mode,available=pt["available"],
                    **{k:pt.get(k) for k in ("terminal_W","aux_W","main_fraction","aux_fraction",
                                             "delta_cl","stall_mps","cl_off","cl_on")}))
        others={k:v for k,v in f["constraints"].items() if k!="stall_speed"}
        complete=f["completion"] is True
        observed=complete and all(finite(v) for v in others.values())
        eligible=observed and not violations(others) and not f.get("stall_quarantine")
        common,grouped=decision(grids,"common"),decision(grids,"grouped")
        status=a.get("status","missing" if complete else "mission_incomplete")
        ledger=m.get("propulsion_research",{}).get("dep_diagnostics",{}).get("power_chain",[])
        stopped=sum(v["bus_terminal_energy_Wh"] for v in ledger if v["segment"] not in ("DER","ICA"))
        data.append(dict(i=n,area=c["wing_area"],count=d["lift_count"],mass_kg=r["mass"]["mission_kg"],
                   outcome=f["outcome"],official_usable=f["usable"],stored_Wh=f["objective_Wh"],
                   terminal_Wh=m.get("terminal_energy_Wh"),lower_Wh=m.get("engineering_energy_stop",{}).get("terminal_energy_lower_Wh"),
                   stopped_segment_Wh=stopped if complete and ledger else None,
                   official_stall_mps=m.get("stall_speed_mps"),kg_per_kWh=r["kg_per_kWh"],
                   status=status,reason=a.get("reason"),common=common,grouped=grouped,
                   other_violations="|".join(violations(others)) if observed else None,
                   shadow_only_pass=bool(eligible and common=="fail" and grouped=="pass"),
                   matched_anchor=r["candidate_id"]==REFERENCE))
    reference=next(row for row in data if row["matched_anchor"])
    replay=bool(reference["stored_Wh"] and abs(reference["stored_Wh"]-49162.43139074656)<.01
                and reference["official_stall_mps"] and abs(reference["official_stall_mps"]-32.347895798235285)<1.e-5)
    report=dict(anchor_reproduced=replay,official_usable=sum(r["official_usable"] for r in data),
                shadow_only_pass=sum(r["shadow_only_pass"] for r in data),
                errors=sum(r["status"] in ("missing","error") for r in data),points=data)
    return report,{"matrix.csv":data,"power_split.csv":grid_rows}
