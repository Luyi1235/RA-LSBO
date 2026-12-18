"""Case B low-speed decision on immutable mission evidence, including replay."""
import math

from . import current, drive_audit
from .domain import DUAL, mass

require = mass.require
SOURCE = "221152428937dad829ece86c3cc1513434d21d2b"
SPEC = dict(dual="current", other="common", grid=[48,5], alpha_deg=8., limit_mps=31.4,
            target=current.SPEC["target"], cap="common_terminal_W", reuse_source=SOURCE,
            unavailable="verified_common_only", invalid="quarantine", thermal_rating_validated=False)
NO_POINT = {"unbracketed","interrupted_bracket","unresolved_current","no_main_point","current_mismatch"}


def _load(row, electrical):
    h = row["hardware_probe"]
    n = row["candidate"]["discrete"]["lift_count"]
    m = row["worker_result"]["metrics"]
    active = [v for g in row["hardware"]["phases"] if g["segment"] in ("DER","ICA") for v in g["drives"]]
    props = [v for v in m["propulsion_research"]["components"] if v["tag"].startswith("lift_prop_")]
    aux = [v for v in electrical["components"] if v["tag"].startswith("lift_prop_")]
    require(len(active)==2*n and len(props)==len(aux)==n, "Incomplete auxiliary loads")
    omega = row["candidate"]["continuous"]["lift_rpm"]*math.pi/30
    pairs = [(v["peak_W"],v["peak_Nm"]) for v in active]
    pairs += [(v["rotor_design_power_W"],v["rotor_design_power_W"]/omega) for v in props]
    pairs += [(v["shaft_W"],v["torque_Nm"]) for v in aux]
    require(all(0 < w < math.inf and 0 < t < math.inf for w,t in pairs), "Invalid auxiliary loads")
    return max(max(w/h["screen_W"], t/h["screen_Nm"]) for w,t in pairs)


def _check_drive(row,e):
    m = row["worker_result"]["metrics"]
    design = drive_audit.keyed(m["component_scaling"]["components"])
    require(e["within_reference_envelope"] and 0 < e["required_max_throttle"] <= 1
            and 0 < e["terminal_power_W"] <= m["maximum_terminal_power_W"]
            and e["soc"] == m["minimum_recorded_soc"], "Inconsistent drive envelope")
    return dict(main_I_ratio=drive_audit.motor_ratio(e,design,False),
                aux_I_ratio=drive_audit.motor_ratio(e,design,True), aux_load=_load(row,e))


def _unknown(row, reason):
    f = row["feedback"]
    return dict(row, low_speed=dict(row["low_speed"],selected="unresolved",reason=reason),
                feedback=dict(f,usable=False,stall_quarantine=reason,outcome="completed_stall_unresolved",
                              constraints=dict(f["constraints"],stall_speed=None),
                              constraint_kinds=dict(f["constraint_kinds"],stall_speed="missing")))


def apply(row):
    """Only a signed stall constraint changes. Do not choose by speed or feasibility."""
    from ra_lsbo.x57_residual import screened
    if row["candidate"]["discrete"]["prop_layout"] != DUAL or not row["feedback"]["completion"]:
        return row
    f, raw = row["feedback"], row["worker_result"]
    m = raw["metrics"]
    s = m["simplified_powered_lift"]
    note = dict(selected="common",native_status=raw["status"],common_g=f["constraints"]["stall_speed"])
    row = dict(row,low_speed=note)
    if f.get("stall_quarantine"):
        return _unknown(row,f["stall_quarantine"])
    if not s["applied"]:
        note.update(selected="dry",reason="no_powered_point")
        return row
    settings = s["settings"]
    require(settings["reference_alpha_deg"]==8. and s["speed_mps"]==31.4 and
            (settings["spanwise_panels"],settings["chordwise_panels"])==(48,5), "Wrong lift settings")
    shadow = m.get("shadow_current",{})
    status = shadow.get("status","missing")
    if status in NO_POINT:
        note.update(reason=status, **_check_drive(row,s["electrical"]))
        if max(note[k] for k in ("main_I_ratio","aux_I_ratio","aux_load")) > 1:
            return _unknown(row,"common_drive_limit")
        return row
    if status != "ok":
        return _unknown(row,"current_"+status)
    current.verify_control(row,shadow)
    ctrl = shadow["control"]
    e = ctrl["electrical"]
    loads = _check_drive(row,e)
    note.update(**loads, terminal_W=e["terminal_power_W"],cap_W=shadow["cap_W"])
    if max(loads.values()) > 1:
        return _unknown(row,"current_drive_limit")
    grid, = [g for g in shadow["grids"] if g["grid"]==48]
    v = grid["current"]
    delta, speed = v["delta_cl"], v["stall_mps"]
    effective = s["dry_clmax"]+delta
    require(math.isclose(grid["common"]["stall_mps"],m["stall_speed_mps"]) and
            math.isclose(v["cl_on"]-v["cl_off"],delta,abs_tol=1.e-10) and effective>0 and
            math.isclose(s["dry_stall_speed_mps"]*math.sqrt(s["dry_clmax"]/effective),speed),
            "Inconsistent Current lift evidence")
    g = speed-31.4
    constraints = dict(f["constraints"],stall_speed=g)
    ok = all(value<=0 for value in constraints.values())
    feedback = dict(f,constraints=constraints,usable=ok,
                    outcome="completed_usable" if ok else "completed_constraint_violation")
    # Preserve the native Common report. All downstream readers, including screened(),
    # must see the same selected speed, CL pair and margin in the effective view.
    selected = dict(s,delta_cl=delta,equivalent_clmax=effective,equivalent_stall_speed_mps=speed,
                    powered_stall_constraint=g,paired={"off":dict(wing_CL=v["cl_off"]),
                                                      "on":dict(wing_CL=v["cl_on"])},
                    electrical=e,rpm_ratio=v["main_fraction"],aux_rpm_ratio=v["aux_fraction"],
                    operating_point_trials=ctrl["main_trials"],control="current")
    metrics = dict(m,common_powered_lift=s,simplified_powered_lift=selected,stall_speed_mps=speed)
    view = dict(raw,metrics=metrics,constraints=dict(raw["constraints"],stall_speed=g),
                status="ok" if ok else "constraint_violation")
    note.update(selected="current",current_g=g,common_usable=f["usable"])
    return screened(dict(row,feedback=feedback,worker_result=view))
