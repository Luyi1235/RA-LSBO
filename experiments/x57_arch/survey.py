"""P0.7. Matched Case B layout screens, no optimizer training or feedback changes."""
from copy import deepcopy
import gzip
import hashlib
from itertools import product, combinations, permutations
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import traceback

import numpy as np

from ra_lsbo.budget import digest
from ra_lsbo.x57_cold_sampling import violations
from ra_lsbo.risk_core.observations import finite
from . import allocation, analysis, current, domain, hardware, recheck

require = domain.mass.require
LAYOUTS = domain.LAYOUTS
SOURCE = "e2a774720ee1ea93a81362dd055cc51e9e60e664"
FOLDER = "x57-arch-b-hardware-b971ee4912-n12"
LEDGER = "57476d110a28dc54176fb50366dacc091717f08a8297d41be648329759a70696"
SETTINGS = "7b8200f365737b7da89b0380907dfa7433268ad6bf30988cbe881c67d281265a"
BLOCKS = [dict(payload_kg=w, wing_area=s, aspect_ratio=a)
          for w, s, a in product((41., 55.), (10.5, 11., 11.5), (10., 12.))]
SLOTS = [(b, family) for b in range(1, len(BLOCKS)+1) for family in LAYOUTS]
REUSE = (3, 9)  # Same design, hardware, mission and slot numbers as the P0.6 joint rows.
FRESH = [i for i in range(1, len(SLOTS)+1) if i not in REUSE]
SPEC = dict(source=SOURCE, ledger_sha256=LEDGER, reuse=list(REUSE), blocks=BLOCKS,
            layouts=list(LAYOUTS), grids=list(allocation.GRIDS), diagnostic_only=True,
            primary=dict(zip(LAYOUTS, ("common", "common", "current"))),
            dual="P0.6 joint, 4 x 157.5 N", hardware=hardware.SPEC, current=current.SPEC,
            transfer="leave one geometry out at fixed payload, paired source with mean offset vs target plane")


def load(home):
    path = Path(home)/"runs"/FOLDER[:-4]/FOLDER/"calls.jsonl.gz"
    if path.exists():
        return path.read_bytes()
    return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[2]),
                                    "cat-file", "blob", SOURCE+":results/"+FOLDER+"/calls.jsonl.gz"])


def matrix(plan, p, templates, *, slots=SLOTS, blocks=BLOCKS):
    require(p.case == "B" and plan["stage"] == "survey" and
            digest({k: plan[k] for k in ("config", "assumptions", "section_tc", "variables")}) == SETTINGS,
            "Wrong Case B physics or design variables")
    points = []
    for block, family in slots:
        x = deepcopy(templates[LAYOUTS.index(family)])
        x["continuous"].update(blocks[block-1])
        if family == domain.DUAL:
            x["discrete"]["lift_count"] = 4
            x["continuous"]["lift_diameter"] = .48
            hardware.survey_model(x)
        require(x["discrete"]["prop_layout"] == family and p.canonical(x) == x
                and max(p.precheck(x).values()) <= 0, "Invalid matched survey design")
        points.append(x)
    return points


def task_for(task, i):
    block, family = SLOTS[i-1]
    x = task["point"]
    require(task["key"] == f"0/shared/{i:03d}" and task["mode"] == "arch_B"
            and x["discrete"]["prop_layout"] == family
            and all(x["continuous"][k] == v for k, v in BLOCKS[block-1].items()), "Incorrect survey slot")
    task = dict(task, survey_probe=True)
    return hardware.task_for(task, i) if family == domain.DUAL else task


def controls(plan, p, data):
    require(plan["stage"] == "survey" and plan["case"] == "B"
            and hashlib.sha256(data).hexdigest() == LEDGER, "P0.6 archive mismatch")
    archive = list(map(json.loads, gzip.decompress(data).splitlines()))
    require([r["evaluation"] for r in archive] == list(range(1, 13)), "Incomplete P0.6 archive")
    selected = {}
    for i in REUSE:
        r = archive[i-1]
        x = plan["rosters"]["0"]["points"][i-1]
        task = task_for(p.request(dict(candidate=x), plan["code"], 0, "shared", i), i)
        spec = dict(task["hardware_probe"], anchor=hardware.CELLS[i-1][0])
        require(r["candidate"] == x and r["candidate_id"] == task["candidate_id"]
                and r["precheck"] == task["precheck"] and r["call_id"] == task["key"]
                and r["hardware_probe"] == spec and r["feedback"]["completion"] is True
                and r["worker_result"]["metrics"]["mission_profile"] == plan["config"]["mission"]
                and recheck.same_masses(r["hardware"]["mass"], task["installed"]), "Unmatched control")
        ledger = domain.expected(p.base, task)[task["design"]][task["mode"]]
        require(all(abs(r["mass"][k]-v) < 1.e-6 for k, v in ledger.items()), "Wrong reference mass")
        selected[i] = r
    current.summarize(list(selected.values()))
    return selected


def install(extra=()):
    """Apply the same three-grid requirement to the two single-group architectures."""
    from problems.x57 import simplified_powered_lift as lift
    native = lift.calculate

    def calculate(candidate, evaluator, diag, settings, report):
        native(candidate, evaluator, diag, settings, report)
        before = candidate.summary.stall_speed, candidate.summary.cl_max_3d
        result = diag["survey_common"] = dict(status="no_official_powered_point", grids=[])
        if not report["applied"]:
            return
        try:
            require(settings["spanwise_panels"] == 48 and settings["chordwise_panels"] == 5
                    and settings["reference_alpha_deg"] == 8. and report["speed_mps"] == 31.4,
                    "Unexpected nominal screen")
            run, _ = allocation.grid_runner(native, candidate, evaluator, diag, settings, report, None)
            for grid in allocation.GRIDS:
                r = report if grid == 48 else run(native, grid)
                require(r["applied"] and r["electrical"]["within_reference_envelope"]
                        and r["electrical"]["soc"] == diag["minimum_recorded_soc"]
                        and 0 < r["electrical"]["terminal_power_W"] <= diag["maximum_terminal_power_W"]
                        and math.isclose(r["rpm_ratio"], report["rpm_ratio"])
                        and math.isclose(r["electrical"]["terminal_power_W"],
                                         report["electrical"]["terminal_power_W"]), "Grid control changed")
                result["grids"].append(dict(grid=grid, common=allocation.compact(r, (1., 1.))))
            if extra:
                result["refined"] = [dict(grid=f"{n}x{chord}",
                                          common=allocation.compact(run(native, n, chord), (1., 1.)))
                                     for n, chord in extra]
            result["status"] = "ok"
        except Exception as exc:
            traceback.print_exc()
            result.update(status="error", reason=str(exc), grids=[])
        require(before == (candidate.summary.stall_speed, candidate.summary.cl_max_3d), "Changed official lift")
    lift.calculate = calculate


def margin(grids, mode):
    verdict = allocation.decision(grids, mode)
    if verdict not in ("pass", "fail", "grid_sensitive"):
        return None
    return 31.4-max(v[mode]["stall_mps"] for v in grids)


def measure(r, *, slots=SLOTS, blocks=BLOCKS, source=None):
    i = r["evaluation"]
    block, family = slots[i-1]
    f, m = r["feedback"], r["worker_result"]["metrics"]
    require(r["diagnostic_only"] and r["score"] is None and f["optimization_loss"] is None
            and (i in REUSE or r.get("survey_probe")), "Unexpected survey scoring")
    done = f["completion"] is True
    is_dual = family == domain.DUAL
    mode = SPEC["primary"][family]
    raw = m.get("shadow_current" if is_dual else "survey_common", {}) if done else {}
    status = raw.get("status", "missing" if done else "mission_incomplete")
    grids = raw.get("grids", []) if status != "error" else []
    load = None
    if is_dual:
        point = current.summarize([r])[0]["points"][0]
        cell = hardware.cell(r, point, r["hardware_probe"]["anchor"], "joint")
        load = cell["max_load_fraction"]
    if status == "ok":
        require(len(grids) == 3 and {g["grid"] for g in grids} == set(allocation.GRIDS),
                "Missing low-speed grid")
        nominal = next(g["common"] for g in grids if g["grid"] == 48)
        require(math.isclose(nominal["stall_mps"], m["stall_speed_mps"], abs_tol=1.e-6)
                and all(math.isclose(g["common"]["terminal_W"], nominal["terminal_W"])
                        and math.isclose(g["common"]["main_fraction"], nominal["main_fraction"])
                        for g in grids), "Common replay mismatch")
    others = {k: v for k, v in f["constraints"].items() if k != "stall_speed"}
    known = done and bool(others) and all(finite(v) for v in others.values())
    verdict = allocation.decision(grids, mode)
    eligible = known and not f.get("stall_quarantine") and not violations(others)
    usable = bool(eligible and status == "ok" and verdict == "pass"
                  and (not is_dual or (load is not None and load <= 1.)))
    require((f["objective_Wh"] is not None) == done and (r["kg_per_kWh"] is not None) == done,
            "Censored response has a score or completed response is missing")
    common = allocation.decision(grids, "common")
    data = dict(i=i, block=block, layout=family, source=source or ("P0.6" if i in REUSE else "P0.7"),
                candidate_id=r["candidate_id"], **blocks[block-1], outcome=f["outcome"],
                official_usable=f["usable"], mode=mode, status=status, reason=raw.get("reason"),
                common=common, common_margin_mps=margin(grids, "common"),
                common_screen=bool(eligible and common == "pass"),
                verdict=verdict, margin_mps=margin(grids, mode) if not f.get("stall_quarantine") else None,
                other_violations="|".join(violations(others)) if known else None,
                quarantined=bool(f.get("stall_quarantine") or verdict == "quarantined"),
                max_aux_load_fraction=load, mission_kg=r["mass"]["mission_kg"],
                stored_Wh=f["objective_Wh"], terminal_Wh=m.get("terminal_energy_Wh") if done else None,
                lower_Wh=m.get("engineering_energy_stop", {}).get("terminal_energy_lower_Wh"),
                final_soc=m.get("final_soc") if done else None, kg_per_kWh=r["kg_per_kWh"],
                screened=usable, screen_kg_per_kWh=r["kg_per_kWh"] if usable else None)
    detail = [dict(i=i, block=block, layout=family, grid=g["grid"], control=k,
                   primary=k == mode, **{v: g[k].get(v) for v in (
                       "available", "terminal_W", "main_fraction", "aux_fraction", "delta_cl", "stall_mps")})
              for g in grids for k in (current.MODES if is_dual else ("common",))]
    return data, detail


def transfer(cells):
    """Predict target geometry from a known source response. Compare on identical paired folds."""
    details, summary = [], []
    by = {(c["layout"], c["block"]): c for c in cells}
    for source, target in permutations(LAYOUTS, 2):
        for metric in ("stored_Wh", "margin_mps"):
            trials = []
            for j, b in enumerate(BLOCKS, 1):
                s, t = by[source, j][metric], by[target, j][metric]
                train = [k for k, x in enumerate(BLOCKS, 1) if k != j
                         and x["payload_kg"] == b["payload_kg"]
                         and by[source, k][metric] is not None and by[target, k][metric] is not None]
                r = dict(source=source, target=target, metric=metric, block=j, **b, n_train=len(train),
                         train_blocks="|".join(map(str, train)), observed=t, source_value=s,
                         baseline=None, transferred=None, baseline_error=None, transfer_error=None,
                         status="missing_pair")
                if s is not None and t is not None:
                    r["status"] = "insufficient_training"
                    if len(train) >= 4:
                        design = [[1., BLOCKS[k-1]["wing_area"]-b["wing_area"],
                                   BLOCKS[k-1]["aspect_ratio"]-b["aspect_ratio"]] for k in train]
                        y = [by[target, k][metric] for k in train]
                        beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
                        if rank == 3:
                            baseline = float(beta[0])
                            predicted = s+mean(by[target, k][metric]-by[source, k][metric] for k in train)
                            r.update(status="ok", baseline=baseline, transferred=predicted,
                                     baseline_error=abs(baseline-t), transfer_error=abs(predicted-t))
                            trials.append(r)
                details.append(r)
            def mae(key):
                return mean(r[key] for r in trials) if trials else None
            plain, shared = mae("baseline_error"), mae("transfer_error")
            summary.append(dict(source=source, target=target, metric=metric, n=len(trials),
                                omitted=len(BLOCKS)-len(trials), baseline_mae=plain, transfer_mae=shared,
                                mae_reduction=hardware.difference(plain, shared),
                                worse_folds=sum(r["transfer_error"] > r["baseline_error"] for r in trials)))
    return summary, details


def summarize(plan, p, controls, rows):
    require(set(controls) == set(REUSE) and [r["evaluation"] for r in rows] == FRESH,
            "Missing, duplicated or reordered flights")
    combined = {**controls, **{r["evaluation"]: r for r in rows}}
    cells, grids, edges = [], [], []
    for i, x in enumerate(plan["rosters"]["0"]["points"], 1):
        r = combined[i]
        t = task_for(p.request(dict(candidate=x), plan["code"], 0, "shared", i), i)
        require(x == r["candidate"] and r["candidate_id"] == t["candidate_id"]
                and r["evaluation"] == i and r["payload_kg"] == t["payload_kg"]
                and recheck.same_masses(t["installed"], r["hardware"]["mass"]), "Survey row mismatch")
        data, detail = measure(r)
        cells.append(data)
        grids.extend(detail)
        edges.extend(dict(i=i, layout=data["layout"], block=data["block"], **v) for v in analysis.edges(p, x))
    require(len(cells) == len(SLOTS) == len({r["candidate_id"] for r in cells}), "Survey roster changed")
    families, pairs = describe(cells, BLOCKS)
    stats, folds = transfer(cells)
    report = dict(diagnostic_only=True, source=SOURCE, reused_calls=len(controls), designs=len(cells),
                  errors=[v["i"] for v in cells if v["status"] in ("missing", "error")],
                  families=families, transfer=stats, motor_thermal_rating_validated=False)
    return report, {"matrix.csv": cells, "grids.csv": grids, "pairs.csv": pairs,
                    "families.csv": families, "boundary.csv": edges, "transfer.csv": stats,
                    "folds.csv": folds}


def describe(cells, blocks):
    pairs = []
    for block, b in enumerate(blocks, 1):
        subset = [v for v in cells if v["block"] == block]
        require([v["layout"] for v in subset] == list(LAYOUTS), "Incomplete matched block")
        for left, right in combinations(subset, 2):
            pairs.append(dict(block=block, **b, left=left["layout"], right=right["layout"],
                              left_screened=left["screened"], right_screened=right["screened"],
                              **{key: hardware.difference(right[key], left[key]) for key in
                                 ("stored_Wh", "terminal_Wh", "final_soc", "margin_mps", "screen_kg_per_kWh")}))
    families = []
    for family in LAYOUTS:
        for payload in sorted({b["payload_kg"] for b in blocks}):
            subset = [v for v in cells if v["layout"] == family and v["payload_kg"] == payload]
            valid = [v for v in subset if v["screened"]]
            best = max(valid, key=lambda v: v["screen_kg_per_kWh"], default={})
            families.append(dict(layout=family, payload_kg=payload, n=len(subset),
                                 complete=sum(v["stored_Wh"] is not None for v in subset),
                                 official_usable=sum(v["official_usable"] for v in subset),
                                 common_screen=sum(v["common_screen"] for v in subset),
                                 screened=len(valid), best_i=best.get("i"), best_kg_per_kWh=best.get("kg_per_kWh"),
                                 sensitive=sum(v["verdict"] == "grid_sensitive" for v in subset),
                                 quarantined=sum(v["quarantined"] for v in subset),
                                 energy_stops=sum(v["outcome"] == "engineering_energy_stop" for v in subset)))
    return families, pairs
