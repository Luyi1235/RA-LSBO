"""Evidence contract for stopping a discharge-only X-57 mission."""

import math

from .risk_core.observations import finite

CAP_WH = 47000.
DISPATCH_WH = CAP_WH - 2000.  # Historical Case B R3 budget, including archived panel labels.


def acceptance_cap(task):
    """R9 requests explicitly use the full battery budget. Preserve older task contracts."""
    if "dispatch_cap_Wh" in task:
        if (task.get("study_revision") != "case_b_r3" or task.get("mode") != "arch_B"
                or task.get("r3_tail_diagnostic") or task["dispatch_cap_Wh"] != CAP_WH):
            raise ValueError("Unexpected Case B dispatch override")
        return CAP_WH
    return DISPATCH_WH if task.get("study_revision") == "case_b_r3" else CAP_WH


def dispatch_cap(task):
    """Only the historical tail diagnostic has a longer horizon than its acceptance limit."""
    cap = acceptance_cap(task)
    if task.get("r3_tail_diagnostic") is True:
        if (task.get("study_revision")!="case_b_r3" or task.get("mode")!="arch_B"
                or not task.get("key","").startswith("0/shared/")):
            raise ValueError("Diagnostic horizon outside isolated R3 panel")
        return CAP_WH
    return cap


STATUS = "engineering_energy_stop"
POLICY = "first_converged_discharge_prefix_over_47000_Wh_v1"
MISSION_SEGMENTS = ("DER", "ICA", "climb_1", "climb_2", "cruise", "decent", "Downleg",
                    "Reserve_Climb", "Reserve_Cruise", "Reserve_Descent", "Baseleg")


def prefix_energy(segments):
    accepted = []
    last_soc = 1.
    for expected, segment in zip(MISSION_SEGMENTS, segments):
        buses = segment.get("electrical_summary", [])
        if segment.get("segment") != expected or segment.get("converged") is not True or len(buses) != 1:
            break
        bus = buses[0]
        energy, duration, min_power, max_power, initial_soc, final_soc = (
            bus.get(key) for key in ("terminal_energy_Wh", "duration_s", "minimum_terminal_power_W",
                                     "maximum_terminal_power_W", "initial_charge_soc", "final_charge_soc"))
        if (bus.get("bus") != "bus" or not all(finite(v) for v in
                                               (energy, duration, min_power, max_power, initial_soc, final_soc))
                or duration <= 0 or min_power < 0 or min_power > max_power or energy < 0
                or not min_power * duration / 3600 - 1e-6 <= energy <= max_power * duration / 3600 + 1e-6
                or not 0 <= final_soc <= initial_soc <= 1
                or not math.isclose(initial_soc, last_soc, rel_tol=0, abs_tol=1e-8)):
            break
        accepted.append({"segment": expected, "terminal_energy_Wh": energy, "duration_s": duration,
                         "initial_soc": initial_soc, "final_soc": final_soc})
        last_soc = final_soc
    lower = math.fsum(s["terminal_energy_Wh"] for s in accepted) if accepted else None
    return lower, accepted


def first_crossing(segments, cap_wh=CAP_WH):
    if cap_wh not in (CAP_WH, DISPATCH_WH):
        raise ValueError("Unknown dispatch budget")
    policy = POLICY if cap_wh==CAP_WH else "first_converged_discharge_prefix_over_45000_Wh_v1"
    _, accepted = prefix_energy(segments)
    for index, segment in enumerate(accepted[:len(MISSION_SEGMENTS) - 1], 1):
        lower = math.fsum(row["terminal_energy_Wh"] for row in accepted[:index])
        if lower > cap_wh:
            return {"policy": policy, "stop_after_segment": segment["segment"],
                    "next_segment_not_started": MISSION_SEGMENTS[index],
                    "completed_segments": index, "terminal_energy_lower_Wh": lower,
                    "terminal_energy_cap_Wh": cap_wh, "natural_completion": None,
                    "prefix": accepted[:index]}
    return None


def stopped_metrics(segments, mission, cap_wh=CAP_WH):
    evidence = first_crossing(segments, cap_wh)
    if evidence is None or len(segments) != evidence["completed_segments"]:
        raise ValueError("Worker stop must occur immediately at the first audited crossing")
    return {"mda_evaluated": True, "usable_terminal_energy_Wh": CAP_WH,
            "mission_profile": mission, "mission_solver_segments": segments,
            **({"dispatch_cap_Wh": cap_wh} if cap_wh != CAP_WH else {}),
            "engineering_energy_stop": evidence}


def verified_stop(raw):
    metrics = raw.get("metrics") or {}
    if (raw.get("status") != STATUS or raw.get("solver_success") is not False
            or raw.get("objective") is not None or (raw.get("constraints") or {}).get("usable_energy") is not None
            or metrics.get("mda_evaluated") is not True or metrics.get("usable_terminal_energy_Wh") != CAP_WH):
        return None
    segments = metrics.get("mission_solver_segments", [])
    cap_wh = metrics.get("dispatch_cap_Wh", CAP_WH)
    if cap_wh not in (CAP_WH, DISPATCH_WH):
        return None
    calculated = first_crossing(segments, cap_wh)
    if (calculated and len(segments) == calculated["completed_segments"]
            and calculated == metrics.get("engineering_energy_stop")):
        return calculated
    return None
