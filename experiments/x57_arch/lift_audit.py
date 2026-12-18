"""Read-only sensitivity on P0.12 and its P0.9 controls. No solver calls or BO feedback."""
import gzip
import json
from math import isclose, sqrt
from statistics import median

from experiments.x57_case_c_payload.prepare import FROZEN
from . import exposure, refinement as q, run
from .domain import LAYOUTS, TIP, DEP, DUAL

LIMIT = 31.4


def measure(s, grids, mode):
    """Absolute CL missing at the least favorable grid, at unchanged mass and speed limit."""
    q.require(s["speed_mps"] == LIMIT and s["settings"]["reference_alpha_deg"] == 8
              and sorted(g["grid"] for g in grids) == [40, 48, 56], "Unexpected diagnostic")
    cl, vd = s["dry_clmax"], s["dry_stall_speed_mps"]
    samples = [g[mode] for g in grids]
    for t in samples:
        q.require(t["available"] and isclose(vd*sqrt(cl/(cl+t["delta_cl"])), t["stall_mps"]),
                  "Inconsistent low speed proxy")
        q.require(all(t[k] == samples[0][k] for k in ("terminal_W", "aux_W")),
                  "Grid-dependent motor setting")
    worst = min(t["delta_cl"] for t in samples)
    return dict(delta_cl=worst, grid_range=max(t["delta_cl"] for t in samples)-worst,
                aux_W=samples[0]["aux_W"], terminal_W=samples[0]["terminal_W"],
                stall=max(t["stall_mps"] for t in samples), gap=max(0., cl*((vd/LIMIT)**2-1)-worst))


def scenarios(items):
    result = []
    for threshold in (0., .02, .05, .10, None):
        chosen = [a for a in items if threshold is None or a["gap"] <= threshold]
        best = max(chosen, key=lambda a: a["kg_per_kWh"])
        result.append(dict(extra_cl=threshold, count=len(chosen), best_block=best["block"],
                           kg_per_kWh=best["kg_per_kWh"]))
    return result


def audit():
    p = run.Problem(FROZEN, "unused")
    base, rows, _, _ = q.replay(p, run.core.HOME)
    old = gzip.decompress(exposure.read(run.core.HOME, "calls.jsonl.gz")).splitlines()[:216]
    controls = [v for v in map(json.loads, old) if v["atlas_probe"]["layout"] != DUAL]
    complete, eligible, seen = [], {f: [] for f in LAYOUTS}, set()
    for r in rows + controls:
        k, f = r["atlas_probe"]["block"], r["atlas_probe"]["layout"]
        v = base[k, f]
        q.require((k, f) not in seen and v["candidate_id"] == r["candidate_id"], "Block mismatch")
        seen.add((k, f))
        if v["status"] == "mission_incomplete":
            q.require(v["kg_per_kWh"] is None, "Unexpected early-stop score")
            continue
        m = r["worker_result"]["metrics"]
        s = m["simplified_powered_lift"]
        grids = m["shadow_current" if f == DUAL else "survey_common"]["grids"]
        q.require(v["status"] == "ok" and v["other_violations"] is not None, "Unknown constraint")
        data = measure(s, grids, v["mode"])
        if f == DUAL:
            complete.append(dict(current=data, common=measure(s, grids, "common")))
        if v["other_violations"] or v["quarantined"] or (f == DUAL and v["max_aux_load_fraction"] > 1):
            continue
        gap = data["gap"]
        q.require((gap == 0) == v["screened"], "Failed baseline replay")
        eligible[f].append(dict(block=k, kg_per_kWh=v["kg_per_kWh"], payload_kg=v["payload_kg"],
                                grid_range=data["grid_range"], gap=gap,
                                equivalent_N=.5*1.225*LIMIT**2*s["wing_area_m2"]*gap))
    q.require(seen == set(base) and len(complete) == 54 and len(eligible[DUAL]) == 52, "Unexpected coverage")
    paired = [(a, base[a["block"], DEP]) for a in eligible[DUAL] if base[a["block"], DEP]["screened"]]
    medians = {mode: {key: median(d[mode][key] for d in complete) for key in complete[0][mode]}
               for mode in ("common", "current")}
    return dict(n_complete=len(complete), medians=medians,
                paired_speed_reduction_mps=median(d["common"]["stall"]-d["current"]["stall"] for d in complete),
                scenarios={f: scenarios(eligible[f]) for f in (TIP, DEP, DUAL)},
                dual_unlimited_vs_dep_baseline=dict(pairs=len(paired),
                    wins=sum(a["kg_per_kWh"] > b["kg_per_kWh"] for a, b in paired)),
                pending=sorted((a for a in eligible[DUAL] if a["gap"] > 0), key=lambda a: a["gap"]))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
