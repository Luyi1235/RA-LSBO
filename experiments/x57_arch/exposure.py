"""Paired Case B nacelle treatments on the P0.9 confirmation and nominal designs."""
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess

from ra_lsbo.budget import digest
from . import atlas, domain, hardware, nacelle, recheck

require = atlas.require
SOURCE = "b8b61b0e4e07a7fb434a0d679a375e916f88ebc4"
FOLDER = "x57-arch-b-atlas-098cee2ca1-n648"
HASHES = {"plan.json": "83c251c8727f9d93ccc5a1d468f42fbdac6bdef4d3c53014e1fa8e43094c2deb",
          "calls.jsonl.gz": "5f4937b11fd03c978c2b635fe607d4fd802cb6129b9a350b5e47f2453754c3c1"}
FRACTION = .8
COUNT = 48
STAGES = {"exposure": "P0.10", "combined": "P0.11", "breadth": "P0.12"}
SPEC = dict(source=SOURCE, sha256=HASHES, auxiliary_exposed_fraction=FRACTION,
            main_exposed_fraction=1., diagnostic_only=True, historical_rows=144)
COMBINED = dict(SPEC, main_exposed_fraction=FRACTION, wingtip_fraction=1.,
                leading_edge_fraction=FRACTION, interpretation="empirical_integration_and_slipstream_proxy")
BREADTH = dict(COMBINED, historical_rows=216, variant="ref", blocks=[1, 72])
SPECS = {"exposure": SPEC, "combined": COMBINED, "breadth": BREADTH}


def count(stage):
    return 72 if stage == "breadth" else COUNT


def read(home, name):
    path = Path(home)/"runs"/FOLDER[:-5]/FOLDER/name
    data = path.read_bytes() if path.exists() else subprocess.check_output([
        "git", "-C", str(Path(__file__).resolve().parents[2]), "cat-file", "blob",
        SOURCE+":results/"+FOLDER+"/"+name])
    require(sha256(data).hexdigest() == HASHES[name], "P0.9 archive mismatch: "+name)
    return data


def build(plan, p, home):
    old = json.loads(read(home, "plan.json"))
    require(plan["stage"] in STAGES and p.case == old["case"] == "B"
            and all(digest(plan[k]) == digest(old[k]) for k in ("config", "variables", "section_tc", "assumptions"))
            and digest(old["atlas"]) == digest(atlas.SPEC), "Changed physical contract")
    stage = plan["stage"]
    broad = stage == "breadth"
    n = count(stage)
    slots, points = [], []
    start, stop = (0, 216) if broad else (504, 648)
    for i, v in enumerate(old["slots"][start:stop], start+1):
        if v["layout"] != domain.DUAL:
            continue
        x = old["rosters"]["0"]["points"][i-1]
        require(x["discrete"]["lift_count"] == 4 and p.canonical(x) == x and
                atlas.identity(x, v["variant"]) == v["physical_id"] and max(p.precheck(x).values()) <= 0,
                "Invalid paired geometry")
        points.append(x)
        slots.append(dict(v, p09_i=i, aux_exposed_fraction=FRACTION))
        if stage != "exposure":
            slots[-1].update(main_exposed_fraction=FRACTION)
        if broad:
            slots[-1]["nominal_panel"] = True
    chosen = None if broad else old["decision"]["chosen"]
    expected = ([(k, "ref") for k in range(1, 73)] if broad else
                [(k, name) for k in range(73, 89) for name in chosen[domain.DUAL]])
    require(len(slots) == n and [(s["block"], s["variant"]) for s in slots] == expected,
            "Invalid paired panel")
    plan.update(seeds=[0], initial=0, total_budget=n, expected_calls=n, checkpoints=[n],
                rosters={"0": dict(points=points)}, slots=slots, exposure=SPECS[plan["stage"]].copy(), direction="diagnostic",
                blocks=old["blocks"][:72] if broad else old["blocks"], chosen=chosen)


def install(task):
    from problems.x57 import component_scaling
    slot = task["atlas_probe"]
    if slot.get("nominal_panel"):
        require(1 <= slot["block"] <= 72 and slot["variant"] == "ref"
                and int(task["task"]) == slot["block"] and slot["p09_i"] == 3*slot["block"]
                and slot.get("main_exposed_fraction") == FRACTION, "Unexpected nominal treatment")
    else:
        require(73 <= slot["block"] <= 88, "Outside confirmation panel")
    require(task["mode"] == "arch_B" and slot["layout"] == task["point"]["discrete"]["prop_layout"]
            == domain.DUAL and slot["aux_exposed_fraction"] == FRACTION
            and task["hardware_probe"] == hardware.atlas_model(task["point"], slot["variant"])
            and "cost_probe" not in task and "nacelle_probe" not in task, "Invalid exposure treatment")
    combined = "main_exposed_fraction" in slot
    require(not combined or slot["main_exposed_fraction"] == FRACTION, "Wrong dual main fraction")
    nacelle.install_wetted(component_scaling, task["point"]["discrete"]["lift_count"], FRACTION,
                           verify_loft=True, include_main=combined)


def controls(plan, p, home):
    old = json.loads(read(home, "plan.json"))
    with gzip.open(io.BytesIO(read(home, "calls.jsonl.gz"))) as stream:
        rows = list(map(json.loads, stream))
    require(len(rows) == 648 and plan["exposure"] == SPECS[plan["stage"]] and len(plan["slots"]) == count(plan["stage"]),
            "Wrong reference campaign")
    panel = slice(0, 216) if plan["stage"] == "breadth" else slice(504, 648)
    if plan["stage"] != "exposure":
        for r in rows[panel]:
            layout = r["atlas_probe"]["layout"]
            if r["feedback"]["completion"]:
                shapes = r["worker_result"]["metrics"]["component_scaling"]["components"]
                target = FRACTION if layout == domain.DEP else 1.
                require(shapes and all(s["exposed_fraction"] == target for s in shapes),
                        "Wrong P0.9 control fractions")
    if plan["stage"] == "breadth":
        cells = atlas.observe(old, p, rows[:216])[0]
        require(plan["chosen"] is None and plan["blocks"] == old["blocks"][:72],
                "Nominal panel must not select hardware")
    else:
        cells = atlas.observe(old, p, rows)[0]
        require(atlas.select(cells[:504])[0] == plan["chosen"] == old["decision"]["chosen"],
                "P0.9 hardware selection changed")
    pairs = []
    for i, slot in enumerate(plan["slots"], 1):
        require(slot.get("main_exposed_fraction", 1.) == plan["exposure"]["main_exposed_fraction"]
                and slot["aux_exposed_fraction"] == FRACTION, "Treatment differs from plan")
        if plan["stage"] == "breadth":
            require(slot.get("nominal_panel") and slot["block"] == i and slot["p09_i"] == 3*i
                    and slot["variant"] == "ref", "Nominal panel mismatch")
        ref = rows[slot["p09_i"]-1]
        x = plan["rosters"]["0"]["points"][i-1]
        task = atlas.task_for(p.request(dict(candidate=x), plan["code"], 0, "shared", i), plan, i)
        require(ref["candidate"] == x and ref["hardware_probe"] == task["hardware_probe"]
                and ref["atlas_probe"]["physical_id"] == slot["physical_id"]
                and recheck.same_masses(ref["hardware"]["mass"], task["installed"]),
                "Unmatched control")
        pairs.append(ref)
    return cells[panel], pairs


def main_area(row):
    shapes = row["worker_result"]["metrics"]["component_scaling"]["components"]
    main = [s for s in shapes if not s["tag"].startswith("lift_prop_")]
    require(len(main) == 2 and {s["tag"] for s in main} == {"propulsor_0", "propulsor_1"},
            "Incorrect main pair")
    return sum(s["full_loft_wetted_m2"] for s in main)


def audit(before, after, *, reference_main=None):
    """Full mission and energy-stop rows both retain the aerodynamic segment receipts."""
    require(before["candidate_id"] == after["candidate_id"] and before["candidate"] == after["candidate"]
            and before["hardware_probe"] == after["hardware_probe"]
            and all(math.isclose(before["mass"][k], after["mass"][k], rel_tol=0., abs_tol=1.e-6)
                    for k in ("mission_kg", "wing_kg", "propulsion_delta_kg", "payload_kg")),
            "Changed mass or hardware")
    def shapes(r):
        return {v["tag"]: v for v in r["worker_result"]["metrics"].get("component_scaling", {}).get("components", [])}
    old, new = shapes(before), shapes(after)
    combined = "main_exposed_fraction" in after["atlas_probe"]
    if combined:
        require(after["atlas_probe"]["main_exposed_fraction"] == FRACTION, "Main fraction mismatch")
        if old:
            reference_main = main_area(before)
    if after["feedback"]["completion"]:
        nacelle.check_trace(after, "exposed80", main_fraction=FRACTION if combined else 1.)
        if combined:
            require(math.isclose(main_area(after), reference_main), "Changed main loft area")
        require(len(new) == 6, "Expected two main and four auxiliary nacelles")
        for tag, shape in new.items():
            if combined or tag.startswith("lift_prop_"):
                require(shape["nominal_exposed_fraction"] == 1., "Wrong initial exposure")
            if old:
                require(all(math.isclose(shape[k], old[tag][k]) for k in
                            ("full_loft_wetted_m2", "applied_diameter_m")), "Changed nacelle geometry")
    reference = {s["segment"]: s["aero"] for s in before["hardware"]["phases"]}
    trace = []
    for phase in after["hardware"]["phases"]:
        aero = phase["aero"]
        orig = reference.get(phase["segment"], next(iter(reference.values())))
        require(math.isclose(aero["aux_wetted_m2"], FRACTION*orig["aux_wetted_m2"])
                and math.isclose(aero["wing_ref_m2"], orig["wing_ref_m2"]),
                "Incorrect installed wetted area")
        if combined:
            require(reference_main and math.isclose(aero["main_wetted_m2"], FRACTION*reference_main),
                    "Incorrect installed main wetted area")
            aero = dict(aero, original_main_wetted_m2=reference_main)
        trace.append(dict(i=after["evaluation"], p09_i=before["evaluation"], segment=phase["segment"],
                          original_wetted_m2=orig["aux_wetted_m2"], **aero))
    return trace


def scores(cells, chosen):
    fixed = atlas.confirm(cells, chosen) if chosen is not None else []
    table, _ = atlas.compare(cells)
    by_block = [r for r in table if r["layout"] == domain.DUAL]
    valid = [r for r in by_block if r["best_eta"] is not None]
    stats = dict(blocks=len(by_block), screened=len(valid), wins=sum(r["gap_pct"] == 0 for r in valid),
                 within_01=sum(r["within_01"] for r in valid), within_03=sum(r["within_03"] for r in valid),
                 within_05=sum(r["within_05"] for r in valid),
                 median_gap_pct=median(r["gap_pct"] for r in valid) if valid else None)
    return stats, fixed, table


def summarize(plan, p, control, rows):
    history, refs = control
    stage = plan["stage"]
    n = count(stage)
    require(len(refs) == len(rows) == n and len(history) == SPECS[stage]["historical_rows"]
            and plan["exposure"] == SPECS[stage],
            "Missing paired observations")
    cells, grids, edges = atlas.observe(plan, p, rows)
    baseline = {v["i"]: v for v in history}
    updated = dict(baseline)
    period = STAGES[plan["stage"]]
    combined = stage != "exposure"
    # Energy stops can lack component reports. Identical hardware has the same loft.
    lofts = {}
    if combined:
        for ref in refs:
            if ref["feedback"]["completion"]:
                name = ref["atlas_probe"]["variant"]
                area = main_area(ref)
                require(math.isclose(lofts.setdefault(name, area), area), "Variable reference loft")
    pairs, trace = [], []
    for r, ref, v in zip(rows, refs, cells):
        slot = r["atlas_probe"]
        j = slot["p09_i"]
        old = baseline[j]
        require(slot["aux_exposed_fraction"] == FRACTION and j == ref["evaluation"]
                and old["physical_id"] == v["physical_id"] and old["layout"] == domain.DUAL,
                "Treatment mismatch")
        require(slot.get("main_exposed_fraction", 1.) == plan["exposure"]["main_exposed_fraction"],
                "Main treatment mismatch")
        trace.extend(audit(ref, r, reference_main=lofts.get(slot["variant"])))
        v.update(source=period, p09_i=j, aux_exposed_fraction=FRACTION)
        if combined:
            v.update(main_exposed_fraction=FRACTION)
        # Comparisons use P0.9 row numbers for stable joins. Only the dual outcomes change.
        updated[j] = dict(v, i=j)
        pairs.append(dict(i=v["i"], p09_i=j, block=v["block"], payload_kg=v["payload_kg"],
                          variant=v["variant"], old_outcome=old["outcome"], outcome=v["outcome"],
                          old_screened=old["screened"], screened=v["screened"],
                          old_official=old["official_usable"], official=v["official_usable"],
                          old_lower_Wh=old["lower_Wh"], lower_Wh=v["lower_Wh"],
                          old_stored_Wh=old["stored_Wh"], stored_Wh=v["stored_Wh"],
                          **{"delta_"+k: hardware.difference(v[k], old[k]) for k in
                             ("stored_Wh", "terminal_Wh", "final_soc", "margin_mps", "screen_kg_per_kWh")}))
    chosen = plan["chosen"]
    b, old_fixed, old_table = scores(history, chosen)
    a, fixed, table = scores(list(updated.values()), chosen)
    def both(before, after):
        return [dict(period=label, **r) for label, data in (("P0.9", before), (period, after)) for r in data]
    delta = [v["delta_stored_Wh"] for v in pairs if v["delta_stored_Wh"] is not None]
    report = dict(diagnostic_only=True, source=SOURCE, new_dual_calls=n, historical_rows=len(history),
                  complete_pairs=len(delta), mean_delta_Wh=mean(delta) if delta else None,
                  gained=[r["p09_i"] for r in pairs if r["screened"] and not r["old_screened"]],
                  lost=[r["p09_i"] for r in pairs if r["old_screened"] and not r["screened"]],
                  dual_before=b, dual_after=a, motor_thermal_rating_validated=False,
                  errors=[v["i"] for v in cells if v["status"] in ("missing", "error")])
    if combined:
        report.update(exposure=plan["exposure"], comparison=period+" vs P0.9", reused_controls=2*n)
    files = {"matrix.csv": cells, "grids.csv": grids, "boundary.csv": edges, "pairs.csv": pairs,
             "aero.csv": trace, "competition.csv": both(old_table, table)}
    if stage == "breadth":
        from .breadth import compare
        report["coverage_before"], before = compare(history)
        report["coverage_after"], after = compare(list(updated.values()))
        files["coverage.csv"] = both(before, after)
    else:
        files["holdout.csv"] = both(old_fixed, fixed)
    return report, files
