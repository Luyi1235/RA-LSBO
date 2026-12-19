"""Read a failed Case B receipt locally. Never dispatch, alter or publish the source."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.budget import digest
from . import domain, policies
from .review_r4 import archived


def reconstruct(metrics):
    """Check simultaneous extrema before reconstructing a direct-drive DC operating point.

    RCAIDE_LEADS 1.2.1 motor and ESC equations. Only for identical main
    propulsors, one throttle group, 537.6 V controller input and 30 W auxiliary
    load. This estimate is for diagnosis only and never populates BO fields.
    """
    motor=metrics["motor_design_records"][0]
    props=metrics["propulsion_research"]["components"]
    n=metrics["propulsion_geometry"]["count"]
    if len(props)!=n or any(p["tag"].startswith("lift_prop_") for p in props):
        raise ValueError("Unsupported propulsion group")
    seg,=[s for s in metrics["mission_solver_segments"] if s["segment"]=="decent"]
    trial=seg["best_evaluable_trial"]
    if not (seg["converged"] and seg["residual_inf"]==trial["residual_inf"] and
            trial["electrical_summary"]==seg["electrical_summary"]):
        raise ValueError("The saved trial does not match the final segment")
    current=trial["unknown_ranges"]["propulsor_0_motor_current"][0]
    duty=trial["unknown_ranges"]["throttle_0"][0]
    voltage=537.6*duty
    esc=voltage*current/props[0]["esc_efficiency"]
    bus=seg["electrical_summary"][0]["minimum_terminal_power_W"]
    if not 0<duty<=1 or not math.isclose(bus,n*esc+30.,rel_tol=0.,abs_tol=1.e-6):
        raise ValueError("Extrema or electrical assumptions do not match")
    gap=current-motor["no_load_current_A"]
    emf=voltage-current*motor["resistance"]
    return dict(segment=seg["segment"],I_A=current,I0_A=motor["no_load_current_A"],
                motor_voltage_V=voltage,current_margin_A=gap,estimated_shaft_W=gap*emf,
                estimated_esc_W=esc,bus_W=bus,aux_W=bus-n*esc,
                tolerance_W=.01+1.e-6*max(abs(bus),abs(n*esc)),
                torque_residual_power_bound_W=abs(seg["residual_inf"]*emf*motor["speed_constant"]))


def reference_check(folder):
    _,rows=archived(folder)
    errors=[]
    for row in rows:
        if not row["feedback"]["completion"] or row["candidate"]["discrete"]["prop_layout"]==domain.DUAL:
            continue
        m=row["worker_result"]["metrics"]
        record=reconstruct(m)
        seg,=[s for s in m["propulsion_research"]["segments"] if s["segment"]==record["segment"]]
        actual=seg["propulsors"][0]["power"]["min"]
        errors.append(abs(record["estimated_shaft_W"]-actual))
    return dict(comparisons=len(errors),max_abs_W=max(errors))


def review(path):
    with ZipFile(path) as z:
        task,pick,raw,audit,start=[json.loads(z.read(k+".json")) for k in
                                  ("request","selection","response","mass","started")]
        if (hashlib.sha256(z.read("response.json")).hexdigest()!=audit["response_sha256"] or
                digest(task)!=start["request_hash"] or task["point"]!=pick["candidate"]):
            raise ValueError("Mismatched receipt")
    p=domain.Problem(FROZEN,"unused",revision=domain.R3)
    if p.space.key(p.candidate_class(**task["point"]))!=task["candidate_id"]:
        raise ValueError("Wrong candidate identity")
    receipt=policies.validate(task,raw,audit,p.required_constraints,
                              domain.expected(FROZEN,task)[task["design"]],isolate=True)
    if "power_chain_failure" not in receipt:
        raise ValueError("Not a power rejection")
    result=dict(task=task["key"],outcome=receipt["outcome"],actual_samples=receipt["power_chain_failure"])
    if task["point"]["discrete"]["prop_layout"]!=domain.DUAL:
        result["descent_estimate"]=reconstruct(raw["metrics"])
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--reference",type=Path,help="Optional original N16 directory")
    args=parser.parse_args()
    answer=review(args.archive)
    if args.reference:
        answer["reference_check"]=reference_check(args.reference)
    print(json.dumps(answer,allow_nan=False,indent=2))
