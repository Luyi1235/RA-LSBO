"""Case B P0.5. Independent auxiliary current reference, offline low-speed screen only."""
from collections import Counter
from copy import deepcopy
from itertools import product
import math
import traceback

from . import allocation as a, drive_audit as audit
from .domain import DUAL, mass

require = mass.require
MODES = ("common", "grouped", "current")
TOL = 1.e-4
SPEC = dict(areas_m2=[10.5, 11.], counts=[4, 8], diameters_m=[.48, .52, .56],
            modes=list(MODES), grids=list(a.GRIDS), limit_mps=31.4,
            target="max of individual DER mean auxiliary currents / corresponding design currents",
            tolerance=TOL, power_cap="official selected terminal W", thermal_rating_validated=False,
            hardware="nominal", source_p04="3989c4a23bc13f026cf3e0b824c692bb0d11e565")


def matrix(p, anchor):
    require(p.case == "B" and anchor["discrete"]["prop_layout"] == DUAL, "Expected dual Case B")
    points = []
    for area, n, diameter in product(SPEC["areas_m2"], SPEC["counts"], SPEC["diameters_m"]):
        x = deepcopy(anchor)
        x["continuous"].update(wing_area=area, lift_diameter=diameter)
        x["discrete"]["lift_count"] = n
        require(max(p.precheck(x).values()) <= 0, "Current probe failed geometry screen")
        points.append(x)
    require(len(points) == 12, "Unexpected current matrix size")
    return points


def solve(pair, design, target, common_rpm, cap, soc):
    """Bracket with fixed main RPM. Over-budget trials can inform the inverse only."""
    from problems.x57 import simplified_powered_lift as lift
    require(0 < target < math.inf and 0 < common_rpm <= 1, "Invalid current reference")
    samples = []
    log = dict(target=target, probe_main_fraction=common_rpm, probes=[])

    def sample(rpm):
        e = pair(common_rpm, rpm)["electrical"]
        ratio = audit.motor_ratio(e, design, True) if e.get("components") else None
        log["probes"].append(dict(aux_fraction=rpm, ratio=ratio, electrical=e))
        if ratio is not None:
            samples.append((rpm, ratio))
        return ratio

    for i in range(10, 1, -1):
        ratio = sample(i/10.)
        if ratio is None or ratio <= target:
            break
    bracket = audit.current_bracket(samples, target)
    if not bracket:
        return None, dict(log, status="unbracketed")
    log["bracket"] = list(bracket)
    lo, hi = bracket
    for _ in range(16):
        if target - dict(samples)[lo] <= TOL:
            break
        mid = (lo+hi)/2
        if sample(mid) is None:
            return None, dict(log, status="interrupted_bracket")
        lo, hi = audit.current_bracket(samples, target)
    if target - dict(samples)[lo] > TOL:
        return None, dict(log, status="unresolved_current")
    log["aux_fraction"] = lo
    point, log["main_trials"] = lift.choose_operating_point(lambda main: pair(main, lo), cap)
    if point is None:
        return None, dict(log, status="no_main_point")
    e = point["electrical"]
    achieved = audit.motor_ratio(e, design, True)
    require(0 < point["rpm_ratio"] <= 1 and 0 < lo <= 1 and e["within_reference_envelope"]
            and 0 < e["terminal_power_W"] <= cap and e["soc"] == soc
            and 0 < e["required_max_throttle"] <= 1
            and all(0 < v["shaft_W"] < math.inf for v in e["components"]), "Invalid selected drive")
    log.update(achieved=achieved, main_ratio=audit.motor_ratio(e, design, False),
               main_fraction=point["rpm_ratio"], unused_W=cap-e["terminal_power_W"])
    if not -1.e-10 <= target-achieved <= TOL:
        return None, dict(log, status="current_mismatch")
    return point, dict(log, status="ok", electrical=e)


def compare(native, candidate, evaluator, diag, settings, official, phases, extra=()):
    result = a.compare(native, candidate, evaluator, diag, settings, official)
    if not official.get("applied"):
        return result
    for g in result["grids"]:
        g["current"] = dict(available=False)
    result["grouped_status"] = result["status"]
    try:
        require(settings["reference_alpha_deg"] == 8. and official["speed_mps"] == SPEC["limit_mps"],
                "Unexpected low-speed screen")
        cap = result["cap_W"]
        pair, props, _ = a.operating_model(candidate, evaluator, diag, settings, cap)
        design = audit.keyed([dict(tag=p.tag, motor_design_current_A=float(p.motor.design_current))
                              for p in props])
        components = {p.tag: dict(esc_efficiency=float(p.electronic_speed_controller.efficiency))
                      for p in props}
        der, = [r for r in phases if r["segment"] == "DER"]
        target = audit.der_equivalent(der["drives"], components, design)
        point, info = solve(pair, design, target, official["rpm_ratio"], cap, diag["minimum_recorded_soc"])
        result.update(status=info["status"], control=info)
        if point:
            run, fixed = a.grid_runner(native, candidate, evaluator, diag, settings, official, point)
            factors = (1., info["aux_fraction"]/point["rpm_ratio"])
            for g in result["grids"]:
                g["current"] = a.compact(run(fixed, g["grid"]), factors)
            if extra:
                result["refined"] = [
                    dict(grid=f"{n}x{chord}", common=a.compact(run(native, n, chord), (1., 1.)),
                         current=a.compact(run(fixed, n, chord), factors)) for n, chord in extra]
    except Exception as exc:
        traceback.print_exc()
        result.update(status="error", reason=str(exc))
    return result


def install(hardware, extra=()):
    from problems.x57 import simplified_powered_lift as lift
    native = lift.calculate

    def calculate(candidate, evaluator, diag, settings, report):
        native(candidate, evaluator, diag, settings, report)
        before = candidate.summary.stall_speed, candidate.summary.cl_max_3d
        try:
            diag["shadow_current"] = compare(native, candidate, evaluator, diag, settings, report,
                                             hardware["phases"], extra)
        except Exception as exc:
            traceback.print_exc()
            diag["shadow_current"] = dict(status="error", reason=str(exc), grids=[])
        require(before == (candidate.summary.stall_speed, candidate.summary.cl_max_3d),
                "Official stall changed")
    lift.calculate = calculate


def verify_control(row, result):
    """Independently recover the target and accepted powers from archived telemetry."""
    m = row["worker_result"]["metrics"]
    control = result["control"]
    der, = [v for v in row["hardware"]["phases"] if v["segment"] == "DER"]
    design = audit.keyed(m["component_scaling"]["components"])
    target = audit.der_equivalent(der["drives"], audit.keyed(m["propulsion_research"]["components"]), design)
    common = m["simplified_powered_lift"]["electrical"]
    cap = common["terminal_power_W"]
    require(math.isclose(target, control["target"]) and cap == result["cap_W"]
            and 0 < cap <= m["maximum_terminal_power_W"], "Changed DER reference or budget")
    selected = {"common": common}
    if result["grouped_status"] == "ok":
        selected["grouped"] = max((v for v in result["trials"] if v["admissible"]),
                                  key=lambda v: v["rpm_ratio"])["electrical"]
    if result["status"] == "ok":
        e = selected["current"] = control["electrical"]
        ratio = audit.motor_ratio(e, design, True)
        require(math.isclose(ratio, control["achieved"]) and -1.e-10 <= target-ratio <= TOL,
                "Inconsistent selected current")
        require(any(t["admissible"] and t["rpm_ratio"] == control["main_fraction"]
                    and t["electrical"] == e for t in control["main_trials"]), "Missing main trial")
    require(len(result["grids"]) == len(a.GRIDS)
            and {g["grid"] for g in result["grids"]} == set(a.GRIDS), "Missing grid records")
    for g in result["grids"]:
        require(all(g[k]["available"] == (k in selected) for k in MODES), "Unexpected grid availability")
    for mode, e in selected.items():
        require(e["within_reference_envelope"] and 0 < e["terminal_power_W"] <= cap
                and e["soc"] == m["minimum_recorded_soc"], "Changed envelope")
        for g in result["grids"]:
            v = g[mode]
            require(v["available"] and math.isclose(v["terminal_W"], e["terminal_power_W"])
                    and 0 < v["main_fraction"] <= 1 and 0 < v["aux_fraction"] <= 1+1.e-12,
                    "Missing or inconsistent grid power")
            if mode == "current":
                require(all(math.isclose(v[k], control[k]) for k in ("main_fraction", "aux_fraction")),
                        "Grid RPM mismatch")
    return {mode: (audit.motor_ratio(e, design, False), audit.motor_ratio(e, design, True))
            for mode, e in selected.items()}


def summarize(rows):
    from ra_lsbo.x57_cold_sampling import violations
    from ra_lsbo.risk_core.observations import finite
    points, splits = [], []
    for r in rows:
        require(r["current_probe"] and r["diagnostic_only"] and r["score"] is None and
                r["feedback"]["optimization_loss"] is None, "Unexpected optimizer feedback")
        m, f, i = r["worker_result"]["metrics"], r["feedback"], r["evaluation"]
        c, d = r["candidate"]["continuous"], r["candidate"]["discrete"]
        done = f["completion"] is True
        result = m.get("shadow_current", {}) if done else {}
        status = result.get("status", "missing" if done else "mission_incomplete")
        grids = result.get("grids", [])
        control = result.get("control", {})
        if status not in ("missing", "error", "no_official_powered_point", "mission_incomplete"):
            require(control and control.get("status") == status, "Missing control evidence")
            ratios = verify_control(r, result)
        else:
            ratios = {}
        others = {k: v for k, v in f["constraints"].items() if k != "stall_speed"}
        observed = done and bool(others) and all(finite(v) for v in others.values())
        eligible = observed and not violations(others) and not f.get("stall_quarantine")
        point = dict(i=i, area=c["wing_area"], count=d["lift_count"], diameter=c["lift_diameter"],
                     outcome=f["outcome"], official_usable=f["usable"], stored_Wh=f["objective_Wh"],
                     terminal_Wh=m.get("terminal_energy_Wh"), final_soc=m.get("final_soc"),
                     lower_Wh=m.get("engineering_energy_stop", {}).get("terminal_energy_lower_Wh"),
                     kg_per_kWh=r["kg_per_kWh"], official_stall_mps=m.get("stall_speed_mps"),
                     other_violations="|".join(violations(others)) if observed else None,
                     status=status, reason=result.get("reason"), cap_W=result.get("cap_W"),
                     target=control.get("target"), achieved=control.get("achieved"),
                     unused_W=control.get("unused_W"))
        for mode in MODES:
            verdict = a.decision(grids, mode)
            if status == "error" and mode == "current":
                verdict = "unobserved"
            point[mode] = verdict
            point[mode+"_min_margin_mps"] = (SPEC["limit_mps"]-max(g[mode]["stall_mps"] for g in grids)
                                             if verdict in ("pass", "fail", "grid_sensitive") else None)
            main, aux = ratios.get(mode, (None, None))
            for g in grids:
                v = g[mode]
                splits.append(dict(i=i, grid=g["grid"], mode=mode, available=v["available"],
                                   main_current_ratio=main, aux_current_ratio=aux,
                                   **{k: v.get(k) for k in ("terminal_W", "aux_W", "main_fraction",
                                        "aux_fraction", "delta_cl", "stall_mps", "cl_off", "cl_on")}))
        point["current_only_vs_common"] = bool(eligible and point["common"] == "fail"
                                              and point["current"] == "pass" and status == "ok")
        points.append(point)
    statuses = dict(Counter(p["status"] for p in points))
    report = dict(statuses=statuses, errors=sum(statuses.get(k, 0) for k in ("missing", "error")),
                  official_usable=sum(p["official_usable"] for p in points),
                  current_only_vs_common=sum(p["current_only_vs_common"] for p in points),
                  decisions={k: dict(Counter(p[k] for p in points)) for k in MODES},
                  diagnostic_only=True, motor_thermal_rating_validated=False, points=points)
    return report, {"matrix.csv": points, "power_split.csv": splits}
