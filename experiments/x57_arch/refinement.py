"""Case B P0.13. Fixed controls across finer grids and auxiliary hardware checks."""
from copy import deepcopy
import json
import math
from pathlib import Path

from ra_lsbo.budget import digest
from . import allocation, atlas, current, domain, exposure, hardware, nacelle, recheck, survey

require = atlas.require
TIP, DEP, DUAL = domain.LAYOUTS
SOURCE = "50dcafbcf95b4ee3579ffac21fd5692277d2e4a5"
FOLDER = "x57-arch-b-breadth-6ffb782956-n72"
MANIFEST = "8597f42535937e26fbabf43bc1f84633e5360d526a1ad281bcf82108ed13b44f"
ONLY = (26, 27, 38, 42, 48, 66)
NEAR = (20, 39, 28)
PASS = (45, 5, 12)
BLOCKS = ONLY + NEAR + PASS
EXTRA = ((64, 5), (64, 7))
ANCHORS = (20, 45)
# Each group changes one coordinate from that count's .48 m / 5200 rpm anchor.
VARIATIONS = [(4, .45, 5200), (4, .69, 5200), (4, .48, 4900), (4, .48, 5900),
              (8, .48, 5200), (8, .45, 5200), (8, .69, 5200), (8, .48, 4500), (8, .48, 5900),
              (12, .48, 5200), (12, .45, 5200), (12, .56, 5200)]
COUNT = 3*len(BLOCKS) + len(ANCHORS)*len(VARIATIONS)
SPEC = dict(source=SOURCE, manifest=MANIFEST, baseline=exposure.SOURCE, exposure=exposure.BREADTH,
            grids=allocation.GRIDS, extra=EXTRA, current_only=ONLY, near=NEAR, passed=PASS,
            anchors=ANCHORS, variations=VARIATIONS, hardware=hardware.SPEC, current=current.SPEC,
            diagnostic_only=True, power_model="ideal_disk_ratio_to_105N_at_0.48m")


def build(plan, p, home):
    require(plan["stage"] == "refinement" and p.case == "B", "Case B refinement only")
    base = dict(plan, stage="breadth")
    exposure.build(base, p, home)
    original = json.loads(exposure.read(home, "plan.json"))
    plan.update(seeds=[0], initial=0, total_budget=COUNT, expected_calls=COUNT, checkpoints=[COUNT],
                blocks=base["blocks"], rosters={"0": dict(points=[])}, slots=[], refinement=SPEC,
                direction="diagnostic")
    for k in BLOCKS:
        for j, f in enumerate(domain.LAYOUTS):
            x = original["rosters"]["0"]["points"][3*(k-1)+j]
            add(plan, p, x, k, f, "ref")
    for k in ANCHORS:
        for count, diameter, rpm in VARIATIONS:
            x = deepcopy(base["rosters"]["0"]["points"][k-1])
            x["continuous"].update(lift_diameter=diameter, lift_rpm=float(rpm))
            x["discrete"]["lift_count"] = count
            add(plan, p, x, k, DUAL, "envelope")
    require(len(plan["slots"]) == COUNT == len({s["physical_id"] for s in plan["slots"]}),
            "Invalid refinement roster")


def add(plan, p, x, k, f, variant):
    require(x["discrete"]["prop_layout"] == f and p.canonical(x) == x and max(p.precheck(x).values()) <= 0,
            "Invalid refinement geometry")
    atlas.extend(plan, [dict(block=k, layout=f, variant=variant, candidate=x)])
    slot = plan["slots"][-1]
    slot.update(refinement=True)
    if f == DUAL:
        require(hardware.envelope_model(x) == hardware.atlas_model(x, variant), "Hardware mismatch")
        slot.update(aux_exposed_fraction=.8, main_exposed_fraction=.8)


def install(task, audit, *, blocks=BLOCKS):
    """Same extra grids for all three families. The mission and official lift stay unchanged."""
    slot = task["atlas_probe"]
    x = task["point"]
    require(task["mode"] == "arch_B" and slot["block"] in blocks and slot["refinement"]
            and x["discrete"]["prop_layout"] == slot["layout"] and task["survey_probe"]
            and slot["physical_id"] == atlas.identity(x, slot["variant"])
            and "nacelle_probe" not in task and "cost_probe" not in task, "Unexpected grid task")
    if slot["layout"] != DUAL:
        require(slot["layout"] in (TIP, DEP) and slot["variant"] == "ref"
                and "hardware_probe" not in task and "aux_exposed_fraction" not in slot
                and "main_exposed_fraction" not in slot, "Unexpected control intervention")
        survey.install(extra=EXTRA)
        return
    from problems.x57 import component_scaling
    require(task["current_probe"] and task["hardware_probe"] == hardware.envelope_model(x)
            and slot["main_exposed_fraction"] == slot["aux_exposed_fraction"] == .8,
            "Wrong auxiliary installation")
    current.install(audit, extra=EXTRA)
    nacelle.install_wetted(component_scaling, x["discrete"]["lift_count"], .8,
                           verify_loft=True, include_main=True)


def replay(p, home):
    from .review_p09 import read_archive, compare_tables
    files, rows, prior, report = read_archive(72, Path(home)/"runs"/FOLDER[:-4], FOLDER, SOURCE, MANIFEST)
    require(prior["stage"] == "breadth" and prior["code"] == "6ffb7829569d9da0e42cf20a6ae4fbec927b30e5",
            "Wrong P0.12 version")
    control = exposure.controls(prior, p, home)
    result, tables = exposure.summarize(prior, p, control, rows)
    require(all(report[k] == v for k, v in result.items()), "P0.12 report mismatch")
    compare_tables(files, {**tables, **recheck.diagnostics(rows)})
    base = {(v["block"], v["layout"]): v for v in control[0] if v["layout"] != DUAL}
    base.update({(v["block"], DUAL): v for v in tables["matrix.csv"]})
    return base, rows, tables, report


def controls(plan, p, home):
    require(digest(plan["refinement"]) == digest(SPEC), "Changed refinement settings")
    base, _, _, report = replay(p, home)
    require(report["coverage_after"]["screened"]["dual_without_tip"] == list(ONLY), "Wrong boundary set")
    for i, slot in enumerate(plan["slots"], 1):
        x = plan["rosters"]["0"]["points"][i-1]
        t = atlas.task_for(p.request(dict(candidate=x), plan["code"], 0, "shared", i), plan, i)
        require(hardware.check_task(t, domain.installed(x, p.config["geometry"])) == t["installed"],
                "Unverified installation")
        if slot["variant"] == "ref":
            original = base[slot["block"], slot["layout"]]
            require(original["physical_id"] == slot["physical_id"] and original["stored_Wh"] is not None,
                    "Wrong replay reference")
    return base


def refined(raw, mode):
    """Retain three-grid classification; also report the conservative five-grid check."""
    expected = [f"{n}x{c}" for n, c in EXTRA]
    rows = raw.get("refined", [])
    require([g["grid"] for g in rows] == expected, "Missing refined grids")
    standard = raw["grids"]
    ref = next(g[mode] for g in standard if g["grid"] == 48)
    for g in rows:
        v = g[mode]
        require(v["available"] and all(math.isclose(v[key], ref[key], rel_tol=1.e-9, abs_tol=1.e-9)
                                      for key in ("terminal_W", "main_fraction", "aux_fraction")),
                "Control point changed on refined grid")
        require(all(math.isfinite(v[key]) for key in ("stall_mps", "delta_cl", "cl_on", "cl_off"))
                and math.isclose(v["cl_on"]-v["cl_off"], v["delta_cl"], abs_tol=1.e-9),
                "Invalid refined lift")
    all_grids = standard + rows
    verdict = allocation.decision(all_grids, mode, list(allocation.GRIDS)+expected)
    margin = None if verdict in ("quarantined", "unobserved") else 31.4-max(
        g[mode]["stall_mps"] for g in all_grids)
    return verdict, margin, [dict(grid=g["grid"], control=mode, **g[mode]) for g in rows]


def installation(row):
    x, m = row["candidate"], row["worker_result"]["metrics"]
    family = x["discrete"]["prop_layout"]
    if family == DUAL:
        require(row["hardware_probe"] == hardware.envelope_model(x), "Wrong sizing model")
        phases = row["hardware"]["phases"]
        require(all(g["aero"]["main_wetted_m2"] > 0 and g["aero"]["aux_wetted_m2"] > 0
                    for g in phases), "Missing wetted area")
    if not row["feedback"]["completion"]:
        return
    comps = m["component_scaling"]["components"]
    target = 1. if family == TIP else .8
    require(comps and all(r["exposed_fraction"] == target and
            math.isclose(r["effective_wetted_m2"], target*r["full_loft_wetted_m2"]) for r in comps),
            "Wrong effective area")
    if family == DUAL:
        nacelle.check_trace(row, "exposed80", main_fraction=.8)
        full = exposure.main_area(row)
        require(all(r["nominal_exposed_fraction"] == 1. for r in comps)
                and all(math.isclose(g["aero"]["main_wetted_m2"], .8*full)
                        for g in row["hardware"]["phases"]), "Main nacelle trim mismatch")


def summarize(plan, p, base, rows, *, blocks=BLOCKS, source="P0.13"):
    count = 3*len(blocks) + len(ANCHORS)*len(VARIATIONS)
    require(len(rows) == count and digest(plan["refinement"]) == digest(SPEC)
            and len(plan["slots"]) == count and all(r.get("diagnostic_only") for r in rows),
            "Wrong campaign")
    cells, grids, edges = atlas.observe(plan, p, rows)
    fine, errors, drift = [], [], []
    for v, r in zip(cells, rows):
        k, f = v["block"], v["layout"]
        x = r["candidate"]["continuous"]
        installation(r)
        spec = r.get("hardware_probe", {})
        v.update(source=source, aux_predicted_W=spec.get("predicted_W"), aux_screen_W=spec.get("screen_W"),
                 aux_screen_Nm=spec.get("screen_Nm"), aux_diameter_m=x["lift_diameter"] if f == DUAL else None,
                 aux_rpm=x["lift_rpm"] if f == DUAL else None, delta_replay_Wh=None,
                 delta_replay_margin_mps=None, refined_common=None, refined_verdict=None,
                 refined_margin_mps=None, refined_pass=None)
        if v["variant"] == "ref":
            old = base[k, f]
            require(old["physical_id"] == v["physical_id"], "Mismatched replay")
            for target, name in (("delta_replay_Wh", "stored_Wh"), ("delta_replay_margin_mps", "margin_mps")):
                v[target] = hardware.difference(v[name], old[name])
            if (v["delta_replay_Wh"] is None or abs(v["delta_replay_Wh"]) > .1
                    or v["delta_replay_margin_mps"] is None or abs(v["delta_replay_margin_mps"]) > 1.e-4
                    or v["official_usable"] != old["official_usable"] or v["screened"] != old["screened"]):
                drift.append(v["i"])
        if v["status"] != "ok":
            if v["status"] in ("missing", "error"):
                errors.append(v["i"])
            continue
        m = r["worker_result"]["metrics"]
        raw = m["shadow_current" if f == DUAL else "survey_common"]
        for mode in (("common", "current") if f == DUAL else ("common",)):
            verdict, margin, detail = refined(raw, mode)
            fine.extend(dict(i=v["i"], block=k, layout=f, **g) for g in detail)
            if mode == "common":
                v["refined_common"] = verdict
            if mode == v["mode"]:
                v.update(refined_verdict=verdict, refined_margin_mps=margin,
                         refined_pass=bool(v["screened"] and verdict == "pass"))
    nominal = {(v["block"], v["layout"]): v for v in cells if v["variant"] == "ref"}
    matched = []
    for k in blocks:
        t, l, u = [nominal[k, f] for f in domain.LAYOUTS]
        matched.append(dict(block=k, focus=k in ONLY, payload_kg=u["payload_kg"],
                            tip=t["refined_pass"], dep=l["refined_pass"], dual=u["refined_pass"],
                            tip_verdict=t["refined_verdict"], dep_verdict=l["refined_verdict"],
                            dual_common=u["refined_common"], dual_current=u["refined_verdict"],
                            dual_margin_mps=u["refined_margin_mps"], dual_three=u["screened"]))
    panel = [v for v in cells if v["variant"] == "envelope"]
    report = dict(diagnostic_only=True, motor_thermal_rating_validated=False, errors=errors,
                  replay_drift=drift, reference_calls=len(nominal), hardware_calls=len(panel),
                  focus_retained=[v["block"] for v in matched if v["focus"] and v["dual"]
                                  and v["tip_verdict"] == "fail"],
                  focus_tip_sensitive=[v["block"] for v in matched if v["focus"]
                                       and v["tip_verdict"] == "grid_sensitive"],
                  focus_dual_sensitive=[v["block"] for v in matched if v["focus"]
                                        and v["dual_current"] == "grid_sensitive"],
                  focus_unresolved=[v["block"] for v in matched if v["focus"] and
                                    (v["dual"] is None or v["tip"] is None
                                     or "quarantined" in (v["dual_current"], v["tip_verdict"]))],
                  hardware_completed=sum(v["stored_Wh"] is not None for v in panel),
                  hardware_unresolved=[v["i"] for v in panel if v["refined_pass"] is None],
                  overload=[v["i"] for v in cells if (v["max_aux_load_fraction"] or 0.) > 1.])
    return report, {"matrix.csv": cells, "grids.csv": grids, "refined.csv": fine, "matched.csv": matched,
                    "boundary.csv": edges}
