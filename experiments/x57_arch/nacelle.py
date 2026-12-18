"""P0.4 Case B auxiliary nacelle sensitivity. No change to production geometry."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from . import cost
from .domain import expected, mass
from ra_lsbo.x57_energy_stop import MISSION_SEGMENTS

require = mass.require
SOURCE = "9fd74e50b0b7f53fa42b990690b4264eab7902f1"
FOLDER = "x57-arch-b-cost-80a2b64073-n12"
LEDGER = "03a4e1d7e9dd975a3b115ba12b059c33f43132e46f95436e308bc1b9a1065238"
# Variant -> (keep auxiliary mass and stopped drag, exposed area, suppress direct CD)
MODES = {"no_parasite": (0, 1., True), "no_wetted": (0, 0., False),
         "exposed80": (1, .8, False)}
CELLS = [(i, name) for i in cost.ANCHORS for name in MODES]
SPEC = dict(diagnostic_only=True, sources=[cost.SOURCE, SOURCE],
            ledger_sha256=[cost.LEDGER, LEDGER], cells=CELLS, modes=MODES,
            fields=["retain_mass_and_folded_drag", "auxiliary_exposed_fraction",
                    "suppress_auxiliary_nacelle_and_pylon_parasite"])


def load(home):
    path = Path(home)/"runs"/FOLDER[:-4]/FOLDER/"calls.jsonl.gz"
    if path.exists():
        return path.read_bytes()
    return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[2]),
                                    "cat-file", "blob", SOURCE+":results/"+FOLDER+"/calls.jsonl.gz"])


def controls(plan, p, allocation_bytes, cost_bytes):
    require(plan["stage"] == "nacelle" and plan["case"] == "B" and
            hashlib.sha256(cost_bytes).hexdigest() == LEDGER, "Wrong P0.3 archive")
    # Both stages use the same four designs, each repeated three times.
    full = cost.controls(plan, p, allocation_bytes)
    rows = list(map(json.loads, gzip.decompress(cost_bytes).splitlines()))
    summary, _ = cost.summarize(full, rows)
    require(summary["complete_blocks"] == 4, "Incomplete P0.3 references")
    clean = {}
    for j, (r, (i, m, d)) in enumerate(zip(rows, cost.CELLS), 1):
        if m or d:
            continue
        t = cost.task_for(p.request(r, plan["code"], 0, "shared", j), j)
        ledger = expected(p.base, t)[t["design"]][t["mode"]]
        require(r["candidate"] == full[i]["candidate"] and r["call_id"] == t["key"]
                and r["worker_result"]["metrics"]["mission_profile"] == plan["config"]["mission"]
                and all(abs(r["mass"][k]-v) < 1e-6 for k,v in ledger.items()),
                "P0.3 reference changed")
        clean[i] = r
    require(set(clean) == set(full), "Missing m0d0 reference")
    return full, clean


def task_for(task, j):
    t = cost.task_for(task, j)
    anchor, name = CELLS[j-1]
    keep, _, _ = MODES[name]
    require(t["cost_probe"]["anchor"] == anchor, "Wrong geometry order")
    t["cost_probe"].update(retain_mass=keep, retain_drag=keep)
    t["nacelle_probe"] = name
    return t


def auxiliary(vehicle):
    return [prop.nacelle for net in vehicle.networks for prop in net.propulsors
            if prop.tag.startswith("lift_prop_")]


def apply_exposure(props, rows, count, fraction, *, include_main=False):
    """Only after native diameter and full loft calculation. Keep the original log."""
    selected = [p for p in props if p.tag.startswith("lift_prop_")]
    by_tag = {r["tag"]: r for r in rows}
    require(len(selected) == count and len({p.nacelle.tag for p in selected}) == count,
            "Auxiliary nacelle identity")
    if include_main:
        main = [p for p in props if not p.tag.startswith("lift_prop_")]
        require(len(main) == 2 and {p.tag for p in main} == {"propulsor_0", "propulsor_1"}
                and len(by_tag) == count+2 and {p.tag for p in selected+main} == set(by_tag),
                "Expected exactly two wingtip mains and the auxiliary group")
        selected.extend(main)
    for p in selected:
        r = by_tag[p.tag]
        full = r["full_loft_wetted_m2"]
        require(full > 0 and r["exposed_fraction"] == 1. and
                math.isclose(p.nacelle.areas.wetted, full), "Unexpected initial exposure")
        p.nacelle.areas.wetted = full * fraction
        r.update(exposed_fraction=fraction, effective_wetted_m2=full*fraction,
                 nominal_exposed_fraction=1.)


def suppress(state, vehicle, count):
    """Zero only auxiliary parasite inputs before the frozen aggregation correction."""
    group = auxiliary(vehicle)
    require(len(group) == count, "Missing aerodynamic nacelles")
    parasite = state.conditions.aerodynamics.coefficients.drag.parasite
    for n in group:
        keys = [n.tag, n.tag+"_pylon"] if n.has_pylon else [n.tag]
        for key in keys:
            # Assign fresh arrays to avoid changing another component through aliases.
            parasite[key].total = np.zeros_like(parasite[key].total)


def install(task):
    """Worker-local hook installed before worker.evaluate imports the frozen functions."""
    from problems.x57 import component_scaling as scaling, propulsion_research as research
    keep, fraction, cut = MODES[task["nacelle_probe"]]
    count = task["point"]["discrete"]["lift_count"]
    require(task["mode"] == "arch_B" and task["cost_probe"]["retain_mass"] ==
            task["cost_probe"]["retain_drag"] == keep, "Invalid sensitivity mode")
    install_wetted(scaling, count, fraction)
    if cut:
        original_total = research.corrected_parasite_total
        def total(native, state, settings, vehicle):
            suppress(state, vehicle, count)
            return original_total(native, state, settings, vehicle)
        research.corrected_parasite_total = total


def install_wetted(scaling, count, fraction, *, verify_loft=False, include_main=False):
    """Apply the exposed area once, after the native loft integration."""
    original = scaling.install_geometry

    def geometry(evaluator, diagnostics, settings):
        original(evaluator, diagnostics, settings)
        native = evaluator.rebuild_propulsors
        def rebuild(config, template, discrete, continuous):
            result = native(config, template, discrete, continuous)
            report = diagnostics["component_scaling"]
            if verify_loft:
                loft = {c["tag"]: c["nacelle_loft_wetted_m2"]
                        for c in diagnostics["propulsion_research"]["components"]}
                require(len(loft) == count+2 and all(
                    r["exposed_fraction"] == 1. and math.isclose(r["full_loft_wetted_m2"], loft[r["tag"]])
                    for r in report["components"]), "Expected unscaled main and auxiliary lofts")
                report.update(installation_rule="tip_plus_lift_auxiliary_only",
                              auxiliary_exposed_fraction=fraction)
            if include_main:
                report.update(installation_rule="tip_plus_lift_all_nacelles",
                              installation_scope="empirical_integration_and_slipstream_proxy",
                              main_exposed_fraction=fraction)
            apply_exposure(evaluator._network(config).propulsors, report["components"], count,
                           fraction, include_main=include_main)
            return result
        evaluator.rebuild_propulsors = rebuild
    scaling.install_geometry = geometry


def observe(seg, task):
    """Observe the actual post-trim component coefficients, before global drag factors."""
    v = seg.analyses.aerodynamics.vehicle
    group = auxiliary(v)
    drag = seg.state.conditions.aerodynamics.coefficients.drag
    para = drag.parasite
    area = float(v.reference_area)
    require(area > 0 and len(group) == task["point"]["discrete"]["lift_count"],
            "Incorrect aerodynamic reference")
    def mean(x):
        value = float(np.mean(x))
        require(math.isfinite(value), "Nonfinite drag component")
        return value
    nac = sum(mean(para[n.tag].total) for n in group)
    pyl = sum(mean(para[n.tag+"_pylon"].total) for n in group if n.has_pylon)
    ref = [getattr(para[n.tag], "reference_area", None) for n in group]
    ratio = None if any(x is None for x in ref) else max(
        abs(mean(x)/(math.pi*float(n.diameter)**2/4)-1) for n,x in zip(group,ref))
    extra = {}
    if "case_b_installation" in task or "main_exposed_fraction" in task.get("atlas_probe", {}):
        mains = [p for net in v.networks for p in net.propulsors if not p.tag.startswith("lift_prop_")]
        require(len(mains) == 2 and {p.tag for p in mains} == {"propulsor_0", "propulsor_1"},
                "Missing wingtip pair in trim")
        extra["main_wetted_m2"] = sum(float(p.nacelle.areas.wetted) for p in mains)
    return dict(**extra, vehicle_ref_m2=area, wing_ref_m2=float(v.wings.main_wing.areas.reference),
                aux_wetted_m2=sum(float(n.areas.wetted) for n in group),
                max_frontal_rel_error=ratio, nacelle_CdA_m2=area*nac, pylon_CdA_m2=area*pyl,
                parasite_CdA_m2=area*mean(para.total), misc_CdA_m2=area*mean(drag.miscellaneous.total),
                induced_CdA_m2=area*mean(drag.induced.total), total_CdA_m2=area*mean(drag.total))


def check_trace(row, name, *, main_fraction=1.):
    components = row["worker_result"]["metrics"]["component_scaling"]["components"]
    aux = [r for r in components if r["tag"].startswith("lift_prop_")]
    _, fraction, cut = MODES[name]
    require(len(aux) == row["candidate"]["discrete"]["lift_count"] and
            len(components) == len(aux)+2, "Missing auxiliary geometry")
    for r in components:
        target = fraction if r["tag"].startswith("lift_prop_") else main_fraction
        require(r["exposed_fraction"] == target and r["full_loft_wetted_m2"] > 0 and
                math.isclose(r["effective_wetted_m2"], target*r["full_loft_wetted_m2"]),
                "Incorrect component exposure")
    wetted = sum(r["effective_wetted_m2"] for r in aux)
    for phase in row["hardware"]["phases"]:
        t = phase["aero"]
        require(math.isclose(t["aux_wetted_m2"], wetted, abs_tol=1e-10) and
                t["wing_ref_m2"] > 0 and t["vehicle_ref_m2"] > 0, "Aero geometry differs from plan")
        direct = t["nacelle_CdA_m2"] + t["pylon_CdA_m2"]
        require(abs(direct) < 1e-10 if cut or not fraction else direct > 0,
                "Incorrect nacelle drag treatment")


def difference(a, b):
    return None if a is None or b is None else a-b


def summarize(controls, rows):
    full, clean = controls
    require(len(rows) == len(CELLS), "Missing P0.4 calls")
    cells, trace = {}, []
    def add(row, i, name, keep, source):
        cell = cost.measure(row, i, keep, keep)
        cell.update(source=source, variant=name)
        cells[i, name] = cell
    for i in cost.ANCHORS:
        add(full[i], i, "nominal", 1, "P0.2")
        add(clean[i], i, "clean", 0, "P0.3")
    for j, (row, (i, name)) in enumerate(zip(rows, CELLS), 1):
        keep = MODES[name][0]
        require(row["evaluation"] == j and row["candidate_id"] == full[i]["candidate_id"]
                and row["candidate"] == full[i]["candidate"] and row["nacelle_probe"] == name
                and row["cost_probe"] == dict(anchor=i, retain_mass=keep, retain_drag=keep)
                and row["diagnostic_only"] and row["score"] is None, "Wrong P0.4 treatment")
        add(row, i, name, keep, "P0.4")
        if row["feedback"]["completion"] is True:
            check_trace(row, name)
        for phase in row["hardware"]["phases"]:
            trace.append(dict(evaluation=j, anchor=i, variant=name, segment=phase["segment"],
                              requested_m2=row["candidate"]["continuous"]["wing_area"],
                              folded_CdA_m2=phase["residual_CdA_m2"], **phase["aero"]))
    gaps = []
    for a,b in ((1,2), (7,8)):
        for metric in ("stored_Wh","terminal_Wh","active_Wh","stopped_Wh",
                       *(k+"_Wh" for k in MISSION_SEGMENTS)):
            def gap(name):
                return difference(cells[b,name][metric], cells[a,name][metric])
            clean_gap, direct_off = gap("clean"), gap("no_parasite")
            gaps.append(dict(area_m2=cells[a,"nominal"]["area_m2"], metric=metric,
                             original=gap("nominal"), clean=clean_gap,
                             parasite_effect=difference(clean_gap,direct_off),
                             other_wetted_effect=difference(direct_off,gap("no_wetted")),
                             remainder=gap("no_wetted"), exposed80=gap("exposed80"),
                             exposure_saving=difference(gap("nominal"),gap("exposed80"))))
    report = dict(diagnostic_only=True, reused_calls=8, sources=SPEC["sources"],
                  completed=sum(r["feedback"]["completion"] is True for r in rows),
                  stored_gaps=[g for g in gaps if g["metric"]=="stored_Wh"],
                  wing_mismatch=sum(abs(t["requested_m2"]-t["wing_ref_m2"]) > 1e-6 for t in trace),
                  reference_unknown=sum(t["max_frontal_rel_error"] is None for t in trace),
                  reference_mismatch=sum((t["max_frontal_rel_error"] or 0.) > 1e-6 for t in trace))
    return report, {"cells.csv": list(cells.values()), "gaps.csv": gaps, "aero.csv": trace}
