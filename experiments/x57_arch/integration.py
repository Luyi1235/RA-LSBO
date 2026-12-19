"""R5 design-space intervention. No optimizer inputs or searched coordinates."""
import math
import numpy as np

from .domain import DUAL, R3, mass

require = mass.require
SPEC = dict(name="dual_installed_drag_scenario_v1", reduction=.04,
            phases=["climb_1","climb_2","cruise","Reserve_Climb","Reserve_Cruise"],
            base="native_aircraft_drag_before_folded_rotors", calibrated=False)


def attach(task):
    require(task.get("study_revision")==R3 and task["mode"]=="arch_B","Wrong design domain")
    if task["point"]["discrete"]["prop_layout"]!=DUAL:
        return task
    require("case_b_installation" in task and "hardware_probe" in task,
            "Expected an installed dual aircraft")
    return dict(task,installed_drag=SPEC)


def fraction(task,tag):
    rule=task.get("installed_drag")
    if rule is None:
        return 0.
    require(rule==SPEC and task.get("study_revision")==R3 and "case_b_installation" in task and
            task["point"]["discrete"]["prop_layout"]==DUAL,"Invalid installed drag contract")
    return SPEC["reduction"] if tag in SPEC["phases"] else 0.


def trim(segment,rate):
    """After each native aerodynamic evaluation, before add_stopped_drag.

    Correct both representations once per native evaluation. Leave lift, pitching
    moment, stopped-rotor drag and all power accounting to the original solver.
    """
    require(rate==SPEC["reduction"] and segment.tag in SPEC["phases"],"Invalid drag phase")
    c=segment.state.conditions
    drag=c.aerodynamics.coefficients.drag
    wind=c.frames.wind.force_vector
    area=float(segment.analyses.aerodynamics.vehicle.reference_area)
    q=np.asarray(c.freestream.dynamic_pressure)
    cd=np.asarray(drag.total,dtype=float)
    require(cd.shape==q.shape==(len(wind),1) and 0.<area<math.inf and np.isfinite(cd+q).all(),
            "Invalid aircraft drag reference")
    delta=np.where(q>0,np.maximum(cd,0.)*rate,0.)
    drag.total=cd-delta
    wind[:,0]+=(q*area*delta)[:,0]
    drag.arch_integration_delta=delta


def audit(segment,rate):
    cd=segment.state.conditions.aerodynamics.coefficients.drag
    base=np.asarray(cd.total)-np.asarray(cd.dep_stopped_rotors)
    delta=np.asarray(cd.arch_integration_delta) if rate else np.zeros_like(base)
    native=base+delta
    require((native>0).all() and np.allclose(delta,rate*native,rtol=1.e-8,atol=1.e-12),
            "Inconsistent installed drag at trim")
    return dict(rate=rate,native_cd=float(native.mean()),reduction_cd=float(delta.mean()),
                installed_cd=float(base.mean()))


def verify(task,phases):
    for phase in phases:
        tag=phase["segment"]
        rate=fraction(task,tag)
        v=phase["installed_drag"]
        aero=phase["aero"]
        require(v["rate"]==rate and (not rate or not phase["command"]) and
                0.<v["native_cd"]<math.inf and 0.<v["installed_cd"]<math.inf and
                math.isclose(v["reduction_cd"],rate*v["native_cd"],abs_tol=1.e-10) and
                math.isclose(v["installed_cd"],v["native_cd"]-v["reduction_cd"],abs_tol=1.e-10)
                and math.isclose(aero["total_CdA_m2"],aero["vehicle_ref_m2"]*v["installed_cd"]+
                                 phase["residual_CdA_m2"],abs_tol=1.e-9),
                "Unverified installed drag in "+tag)
