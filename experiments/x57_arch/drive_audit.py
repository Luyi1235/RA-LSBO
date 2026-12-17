"""P0.5 preparation. Read the pinned P0.2 ledger without dispatching any workers."""
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from . import allocation, cost
from .domain import mass

require = mass.require


def keyed(items):
    by_tag = {r["tag"]: r for r in items}
    require(len(items) == len(by_tag), "Duplicate component")
    return by_tag


def motor_ratio(electrical, design, auxiliary):
    components = keyed(electrical["components"])
    require(components.keys() == design.keys(), "Incomplete motor ledger")
    values = []
    for tag, r in components.items():
        if tag.startswith("lift_prop_") != auxiliary:
            continue
        current = r["motor_current_A"]
        ref = design[tag]["motor_design_current_A"]
        require(0 < current < math.inf and 0 < ref < math.inf, "Invalid motor current")
        values.append(current / ref)
    require(values, "No motors in group")
    return max(values)


def der_equivalent(drives, components, design):
    """Maximum per-motor mean I/I_design at constant output voltage, fixed ESC efficiency."""
    active = keyed(drives)
    require(set(active) == {tag for tag in design if tag.startswith("lift_prop_")},
            "DER drive coverage")
    ratios = []
    for tag, drive in active.items():
        eta = components[tag]["esc_efficiency"]
        voltage = drive["actual_mean_V"]
        require(0 < eta <= 1 and 0 < voltage < math.inf and
                math.isclose(drive["duty_min"]*drive["dc_max_V"], voltage) and
                math.isclose(drive["duty_max"]*drive["dc_min_V"], voltage),
                "Unverified DER voltage")
        current = drive["input_mean_W"]*eta/voltage
        require(0 < current < math.inf, "Invalid drive input")
        ratios.append(current/design[tag]["motor_design_current_A"])
    return max(ratios)


def current_bracket(samples, target):
    """Return observed auxiliary RPM fractions bounding a current target. No extrapolation."""
    points = sorted(samples)
    for i, (rpm, ratio) in enumerate(points):
        require(0 < rpm <= 1 and 0 < ratio < math.inf, "Invalid sample")
        if i:
            require(points[i-1][0] < rpm and points[i-1][1] < ratio, "Ambiguous current map")
    lower = [rpm for rpm, ratio in points if ratio <= target]
    upper = [rpm for rpm, ratio in points if ratio >= target]
    return (max(lower), min(upper)) if lower and upper else None


def inspect(row):
    f = row["feedback"]
    m = row["worker_result"]["metrics"]
    out = dict(i=row["evaluation"], outcome=f["outcome"], official_usable=f["usable"])
    if f["completion"] is not True:
        return dict(out, observed=False)
    s, a = m["simplified_powered_lift"], m["shadow_allocation"]
    require(s["applied"] and a["status"] == "ok" and s["speed_mps"] == 31.4 and
            s["settings"]["reference_alpha_deg"] == 8., "Unexpected low-speed screen")
    common = s["electrical"]
    design = keyed(m["component_scaling"]["components"])
    require(len(design) == row["candidate"]["discrete"]["lift_count"]+2,
            "Design current coverage")
    cap = a["cap_W"]
    require(common["within_reference_envelope"] and cap == common["terminal_power_W"]
            and 0 < cap <= m["maximum_terminal_power_W"], "Changed power bound")
    decisions = [allocation.decision(a["grids"], k) for k in ("common","grouped")]
    require(all(v in ("pass","fail","grid_sensitive") for v in decisions),
            "Missing or quarantined low-speed result")
    selected = max((t for t in a["trials"] if t["admissible"]), key=lambda t:t["rpm_ratio"])
    grouped = selected["electrical"]
    require(grouped["within_reference_envelope"] and 0 < grouped["terminal_power_W"] <= cap
            and grouped["soc"] == common["soc"] == m["minimum_recorded_soc"],
            "Invalid grouped operating point")
    main, aux = a["group_weights"]
    for grid in a["grids"]:
        pt = grid["grouped"]
        require(math.isclose(pt["terminal_W"],grouped["terminal_power_W"]) and
                math.isclose(pt["aux_fraction"],aux*selected["rpm_ratio"]) and
                math.isclose(pt["main_fraction"],main*selected["rpm_ratio"]),
                "Grid and electrical trial disagree")
    der = next(r for r in row["hardware"]["phases"] if r["segment"]=="DER")
    target = der_equivalent(der["drives"], keyed(m["propulsion_research"]["components"]), design)
    samples = [(t["rpm_ratio"]*aux, motor_ratio(t["electrical"], design, True))
               for t in a["trials"] if t["admissible"]]
    full = next(t for t in a["trials"] if t["rpm_ratio"] == 1.)
    require(aux == 1. and not full["admissible"] and
            full["electrical"]["terminal_power_W"] > cap, "Unexpected full-speed trial")
    worst = max(g["grouped"]["stall_mps"] for g in a["grids"])
    return dict(out, observed=True, common=decisions[0], grouped=decisions[1],
                worst_grid_margin_mps=31.4-worst,
                common_aux_I_ratio=motor_ratio(common,design,True),
                grouped_aux_I_ratio=motor_ratio(grouped,design,True),
                grouped_main_I_ratio=motor_ratio(grouped,design,False),
                grouped_cell_A=grouped["cell_current_A"], grouped_pack_V=grouped["pack_voltage_V"],
                unused_cap_W=cap-grouped["terminal_power_W"],
                grouped_aux_rpm_fraction=selected["rpm_ratio"]*aux,
                der_mean_aux_I_ratio=target, der_current_rpm_bracket=current_bracket(samples,target),
                rejected_full_aux_I_ratio=motor_ratio(full["electrical"],design,True))


def audit(data):
    require(hashlib.sha256(data).hexdigest()==cost.LEDGER, "P0.2 ledger SHA256 mismatch")
    rows = list(map(json.loads, gzip.decompress(data).splitlines()))
    require([r["evaluation"] for r in rows] == list(range(1,13)), "Missing P0.2 calls")
    results = list(map(inspect, rows))
    valid = [r for r in results if r["observed"]]
    fields = ("common_aux_I_ratio","grouped_aux_I_ratio","grouped_main_I_ratio",
              "der_mean_aux_I_ratio","rejected_full_aux_I_ratio","unused_cap_W",
              "grouped_cell_A","grouped_pack_V")
    stats = {}
    for key in fields:
        values = [r[key] for r in valid]
        stats[key] = dict(min=min(values), max=max(values), mean=mean(values))
    return dict(source=cost.SOURCE, ledger_sha256=cost.LEDGER, new_calls=0,
                observed=len(valid), motor_thermal_rating_validated=False,
                diagnostic_only=True, ranges=stats, rows=results)


if __name__ == "__main__":
    print(json.dumps(audit(cost.load(Path("D:/RA-LSBO"))), indent=2, allow_nan=False))
