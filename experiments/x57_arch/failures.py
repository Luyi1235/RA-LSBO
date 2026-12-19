"""Case B point-level physical rejection. No relaxation of the frozen energy-chain test."""
import math
from pathlib import Path

import numpy as np

from ra_lsbo.budget import digest
from ra_lsbo.x57_cold_feedback import normalize
from ra_lsbo.x57_energy_stop import MISSION_SEGMENTS, prefix_energy, first_crossing, dispatch_cap
from experiments.x57_case_c_payload.mass import require

VERSION="case_b_point_rejection_v1"
OUTCOME="invalid_propulsion_power"
MESSAGE="Nonphysical/unaccounted propulsion power or conversion losses"


def violations(tag,times,bus,rotors,controllers,names):
    """Locate the worst sample of each violated inequality, including the final sample."""
    t=np.asarray(times,dtype=float).reshape(-1)
    b=np.asarray(bus,dtype=float).reshape(-1)
    p=np.asarray(rotors,dtype=float)
    q=np.asarray(controllers,dtype=float)
    require(p.shape==q.shape==(len(names),len(t)) and b.shape==t.shape and len(t)>1 and
            len(names)>0 and np.all(np.diff(t)>0) and all(np.isfinite(a).all() for a in (t,b,p,q)),
            "Invalid power histories")
    net=q.sum(axis=0)
    tol=.01+1.e-6*np.maximum(np.abs(b),np.abs(net))
    rows=[]
    for field,margin in (("negative_shaft",p),("negative_conversion_loss",q-p),
                         ("unaccounted_bus_power",(b-net)[None,:])):
        excess=-margin-tol
        if np.any(excess>0):
            k,j=map(int,np.unravel_index(excess.argmax(),excess.shape))
            single=field!="unaccounted_bus_power"
            rows.append(dict(segment=str(tag),condition=field,sample_index=j,time_s=float(t[j]),
                             count=int((excess>0).sum()),propulsor=str(names[k]) if single else None,
                             rotor_W=float(p[k,j]) if single else None,esc_W=float(q[k,j]) if single else None,
                             bus_W=float(b[j]),total_esc_W=float(net[j]),margin_W=float(margin[k,j]),
                             tolerance_W=float(tol[j]),excess_W=float(excess[k,j])))
    return rows


def capture(nexus,evaluator):
    net=evaluator._network(nexus.vehicle_configurations.base)
    bus,=net.busses.values()
    props=list(net.propulsors)
    rows=[]
    for s in nexus.results.base.segments.values():
        c=s.conditions
        rows.extend(violations(s.tag,c.frames.inertial.time,c.energy[bus.tag].power_draw,
            [np.asarray(c.energy.converters[p.rotor.tag].power).reshape(-1) for p in props],
            [np.asarray(c.energy.modulators[p.electronic_speed_controller.tag].inputs.power).reshape(-1)
             for p in props],[p.tag for p in props]))
    return rows


def power_receipt(task,raw,audit,required,checks):
    """Accept a charged missing response only for this verified physical-domain error."""
    m=raw.get("metrics") or {}
    origin=m.get("failure_origin") or {}
    require(task["mode"]=="arch_B" and task.get("study_revision")=="case_b_r3"
            and not task.get("r3_tail_diagnostic") and audit["request_hash"]==digest(task)
            and raw["status"]=="evaluation_error:ValueError" and raw["solver_success"] is False
            and raw["objective"] is None and raw.get("constraints")=={"solver":1.}
            and m.get("mda_evaluated") is True and m.get("exception")=="ValueError"
            and m.get("failure_message")=="ValueError: "+MESSAGE
            and m.get("failure_stage")=="procedure.post_process"
            and m.get("last_completed_stage")=="procedure.missions.design_mission"
            and origin.get("function")=="energy_chain"
            and Path(str(origin.get("file","")).replace(chr(92),"/")).name=="dep_diagnostics.py"
            and m.get("mission_profile")==task["config"]["mission"],
            "Unverified propulsion rejection")
    segments=m["mission_solver_segments"]
    _,prefix=prefix_energy(segments)
    require(len(prefix)==len(segments)==len(MISSION_SEGMENTS) and not first_crossing(segments,dispatch_cap(task)),
            "Missing, invalid, or late mission evidence")
    mass=audit["mass"]
    require(all(math.isclose(mass[k],v,rel_tol=0.,abs_tol=1.e-6) for k,v in checks[task["mode"]].items())
            and [s["tag"] for s in audit["segments"]]==list(MISSION_SEGMENTS)
            and all(math.isclose(s[k],mass["mission_kg"],rel_tol=0.,abs_tol=1.e-6)
                    for s in audit["segments"] for k in ("minimum_kg","maximum_kg")),
            "Invalid power-rejection mass record")
    data=audit.get("power_chain_failure",[])
    # New workers record the actual samples. Older audited receipts can still be read.
    if "power_chain_failure" in audit:
        require(data and all(r["condition"] in ("negative_shaft","negative_conversion_loss","unaccounted_bus_power")
                    and r["segment"] in MISSION_SEGMENTS and r["margin_W"] < -r["tolerance_W"] < 0
                    for r in data),"Power failure has no corroborating samples")
    f=normalize(raw,required,task["precheck"],"rcaide")
    require(f["completion"] is None and f["objective_Wh"] is None and not f["usable"]
            and all(f["constraints"][k] is None for k in required if k not in task["precheck"]),
            "Physical rejection may not supply numerical targets")
    f.update(outcome=OUTCOME,physical_rejection="propulsion_power_chain")
    return dict(task=task["task"],design=task["design"],mode=task["mode"],source=task["source"],
                candidate_id=task["candidate_id"],layout=task["point"]["discrete"]["prop_layout"],
                outcome=OUTCOME,usable=False,stored_Wh=None,terminal_Wh=None,final_soc=None,stall_g=None,
                structure_g=None,terminal_lower_Wh=None,prefix_segments=len(prefix),mass=mass,feedback=f,
                power_chain_failure=data)
