"""Case B P0.8. Independent response validation and a paired DEP installation sensitivity."""
from copy import deepcopy
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np

from ra_lsbo.budget import digest
from . import analysis, domain, hardware, recheck, survey

require = survey.require
CODE = "b3c331425f3e0bb4443bfe31c8e512200af385da"
SOURCE = "6d483aba834df3332aef2f605e0e35257323f946"
FOLDER = "x57-arch-b-survey-b3c331425f-n36"
LEDGER = "a963412a2d5690e107250d2f491bd75005e8c34ab77e39f8d5022c2443887c1f"
BLOCKS = [dict(payload_kg=w, wing_area=s, aspect_ratio=a)
          for w, s, a in product((41., 55.), (10.25, 10.75, 11.25), (11., 12.5))]
PRIMARY = [(b, layout) for b in range(1, len(BLOCKS)+1) for layout in domain.LAYOUTS]
SLOTS = PRIMARY + [(b, domain.DEP) for b in range(1, len(BLOCKS)+1)]
METRICS = ("stored_Wh", "margin_mps")
EXPOSURE = "leading_edge_exposed_fraction"
SPEC = dict(source=SOURCE, ledger_sha256=LEDGER, survey=survey.SPEC, blocks=BLOCKS,
            slots=SLOTS, primary_count=len(PRIMARY), dep_exposure=[.8, 1.], diagnostic_only=True,
            rule="Minimum pooled P0.7 leave-one-out MAE for each target and metric. Local wins ties.")


def load(home):
    path = Path(home)/"runs"/FOLDER[:-4]/FOLDER/"calls.jsonl.gz"
    if path.exists():
        return path.read_bytes()
    return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[2]),
                                    "cat-file", "blob", SOURCE+":results/"+FOLDER+"/calls.jsonl.gz"])


def variant(i):
    require(1 <= i <= len(SLOTS), "Unknown validation slot")
    return "nominal" if i <= len(PRIMARY) else "dep_full"


def matrix(plan, p, templates):
    require(plan["stage"] == "validation" and plan["config"]["component_scaling"][EXPOSURE] == .8
            and not any(b in survey.BLOCKS for b in BLOCKS), "Unexpected validation design")
    return survey.matrix(dict(plan, stage="survey"), p, templates, slots=SLOTS, blocks=BLOCKS)


def task_for(task, i):
    name = variant(i)
    block, family = SLOTS[i-1]
    x = task["point"]
    require(task["key"] == f"0/shared/{i:03d}" and task["mode"] == "arch_B"
            and x["discrete"]["prop_layout"] == family
            and all(x["continuous"][k] == v for k, v in BLOCKS[block-1].items())
            and task["config"]["component_scaling"][EXPOSURE] == .8, "Incorrect validation slot")
    task = dict(task, survey_probe=True, validation_probe=name)
    if name == "dep_full":
        require(family == domain.DEP, "Only DEP exposure can vary")
        task["config"] = deepcopy(task["config"])
        task["config"]["component_scaling"][EXPOSURE] = 1.
    return hardware.task_for(task, i) if family == domain.DUAL else task


def fit(cells, stats):
    """Only historical responses. Store all baselines and offsets before any new calls."""
    gate, predictors = [], []
    for target, metric in product(domain.LAYOUTS, METRICS):
        options = [v for v in stats if v["target"] == target and v["metric"] == metric]
        require(len(options) == 2 and all(v["n"] == 12 for v in options), "Incomplete historical folds")
        best = min(options, key=lambda v: v["transfer_mae"])
        source = best["source"] if best["mae_reduction"] > 0 else target
        gate.append(dict(target=target, metric=metric, selected=source,
                         local_mae=best["baseline_mae"], best_transfer_mae=best["transfer_mae"]))
        for block, b in enumerate(BLOCKS, 1):
            def sample(layout):
                rows = sorted((v for v in cells if v["layout"] == layout and v["payload_kg"] == b["payload_kg"]),
                              key=lambda v: v["block"])
                require(len(rows) == 6 and all(math.isfinite(v[metric]) for v in rows), "Missing training pair")
                return rows
            train = sample(target)
            X = [[1., v["wing_area"]-b["wing_area"], v["aspect_ratio"]-b["aspect_ratio"]] for v in train]
            beta, _, rank, _ = np.linalg.lstsq(X, [v[metric] for v in train], rcond=None)
            require(rank == 3, "Rank deficient target model")
            for opt in options:
                old = sample(opt["source"])
                require([r["block"] for r in old] == [r["block"] for r in train], "Unpaired training")
                predictors.append(dict(block=block, target=target, metric=metric, source=opt["source"],
                                       selected=source, baseline=float(beta[0]),
                                       offset=mean(t[metric]-s[metric] for t, s in zip(train, old))))
    return dict(gate=gate, predictors=predictors)


def attach(plan, p, old, data06, data07):
    require(plan["validation"] == SPEC and old["code"] == CODE
            and hashlib.sha256(data07).hexdigest() == LEDGER, "Wrong survey archive")
    controls = survey.controls(old, p, data06)
    rows = list(map(json.loads, gzip.decompress(data07).splitlines()))
    report, files = survey.summarize(old, p, controls, rows)
    require(not report["errors"] and not any(x in old["rosters"]["0"]["points"]
            for x in plan["rosters"]["0"]["points"]), "Invalid holdout or incomplete survey")
    plan["frozen"] = fit(files["matrix.csv"], report["transfer"])
    plan["frozen_sha256"] = digest(plan["frozen"])
    check_lock(plan)


def check_lock(plan):
    require(plan["stage"] == "validation" and plan["validation"] == SPEC and "frozen" in plan
            and len(plan["frozen"]["predictors"]) == 144 and len(plan["frozen"]["gate"]) == 6
            and digest(plan["frozen"]) == plan["frozen_sha256"], "Missing or changed P0.7 predictions")


def evaluate(frozen, cells):
    """Score each transfer on matched observations. Missing source falls back to local for the gate."""
    by = {(v["block"], v["layout"]): v for v in cells}
    require(len(by) == len(cells) == len(PRIMARY) and all(v["variant"] == "nominal" for v in cells),
            "Expected nominal observations only")
    trials, scores, results, decisions = [], [], [], []
    for r in frozen["predictors"]:
        k, source, target, metric = (r[q] for q in ("block", "source", "target", "metric"))
        s, t = by[k, source][metric], by[k, target][metric]
        pred = None if s is None else s+r["offset"]
        b = BLOCKS[k-1]
        trials.append(dict(**r, **b, extrapolated=b["wing_area"] < 10.5 or b["aspect_ratio"] > 12.,
                           source_value=s, observed=t, transferred=pred,
                           baseline_error=None if t is None else abs(t-r["baseline"]),
                           transfer_error=None if t is None or pred is None else abs(t-pred)))
    for choice in frozen["gate"]:
        target, metric, selected = (choice[k] for k in ("target", "metric", "selected"))
        group = [r for r in trials if r["target"] == target and r["metric"] == metric]
        for source in domain.LAYOUTS:
            if source == target:
                continue
            valid = [r for r in group if r["source"] == source and r["transfer_error"] is not None]
            scores.append(dict(target=target, metric=metric, source=source, n=len(valid),
                               omitted=len(BLOCKS)-len(valid), **errors(valid, "transfer_error")))
        # Local predictions are identical across both candidate sources.
        reference = selected if selected != target else group[0]["source"]
        valid = []
        for r in group:
            if r["source"] != reference:
                continue
            fallback = selected != target and r["transferred"] is None
            pred = r["baseline"] if selected == target or fallback else r["transferred"]
            t = r["observed"]
            point = dict(block=r["block"], target=target, metric=metric, selected=selected,
                         extrapolated=r["extrapolated"], fallback=fallback, observed=t,
                         baseline=r["baseline"], predicted=pred, baseline_error=r["baseline_error"],
                         gate_error=None if t is None else abs(pred-t))
            decisions.append(point)
            if t is not None:
                valid.append(point)
        def unsafe(key):
            return sum(r["observed"] < 0 <= r[key] for r in valid) if metric == "margin_mps" else None
        results.append(dict(**choice, n=len(valid), omitted=len(BLOCKS)-len(valid),
                            fallback=sum(r["fallback"] for r in valid),
                            local_false_pass=unsafe("baseline"), gate_false_pass=unsafe("predicted"),
                            **errors(valid, "gate_error")))
    return trials, scores, results, decisions


def errors(rows, key):
    local = mean(r["baseline_error"] for r in rows) if rows else None
    test = mean(r[key] for r in rows) if rows else None
    return dict(baseline_mae=local, test_mae=test, mae_reduction=hardware.difference(local, test),
                worse=sum(r[key] > r["baseline_error"] for r in rows))


def wetted(task, r):
    fraction = task["config"]["component_scaling"][EXPOSURE]
    audit = r["worker_result"]["metrics"].get("component_scaling", {})
    if not audit.get("components") and not r["feedback"]["completion"]:
        return None
    props = audit["components"]
    require(audit["settings"] == task["config"]["component_scaling"] and len(props) == 6
            and len({v["tag"] for v in props}) == 6
            and all(v["exposed_fraction"] == fraction and v["full_loft_wetted_m2"] > 0
                    and math.isclose(v["effective_wetted_m2"], v["full_loft_wetted_m2"]*fraction)
                    for v in props), "DEP installation not realized")
    return sum(v["effective_wetted_m2"] for v in props)


def sensitivity(cells):
    effects = []
    for k, b in enumerate(BLOCKS, 1):
        tip, dep, dual, full = [v for v in cells if v["block"] == k]
        require(dep["candidate_id"] == full["candidate_id"] and
                math.isclose(dep["mission_kg"], full["mission_kg"]), "Exposure changed design or mass")
        if None not in (dep["dep_wetted_m2"], full["dep_wetted_m2"]):
            require(math.isclose(dep["dep_wetted_m2"], .8*full["dep_wetted_m2"]), "DEP loft changed")
        diff = hardware.difference
        effects.append(dict(block=k, **b, nominal=dep["i"], full=full["i"],
                            nominal_screened=dep["screened"], full_screened=full["screened"],
                            tip_screened=tip["screened"], dual_screened=dual["screened"],
                            delta_Wh=diff(full["stored_Wh"], dep["stored_Wh"]),
                            delta_margin_mps=diff(full["margin_mps"], dep["margin_mps"]),
                            nominal_minus_tip_Wh=diff(dep["stored_Wh"], tip["stored_Wh"]),
                            full_minus_tip_Wh=diff(full["stored_Wh"], tip["stored_Wh"]),
                            nominal_minus_dual_Wh=diff(dep["stored_Wh"], dual["stored_Wh"]),
                            full_minus_dual_Wh=diff(full["stored_Wh"], dual["stored_Wh"])))
    return effects


def summarize(plan, p, rows):
    check_lock(plan)
    require([r["evaluation"] for r in rows] == list(range(1, len(SLOTS)+1)), "Incomplete validation")
    cells, grids, edges = [], [], []
    for i, r in enumerate(rows, 1):
        x = plan["rosters"]["0"]["points"][i-1]
        task = task_for(p.request(dict(candidate=x), plan["code"], 0, "shared", i), i)
        require(r["candidate"] == x and r["candidate_id"] == task["candidate_id"]
                and r["call_id"] == task["key"] and r["validation_probe"] == variant(i)
                and r["survey_probe"] and r["payload_kg"] == task["payload_kg"]
                and r.get("hardware_probe") == task.get("hardware_probe")
                and recheck.same_masses(task["installed"], r["hardware"]["mass"]), "Validation row mismatch")
        v, detail = survey.measure(r, slots=SLOTS, blocks=BLOCKS, source="P0.8")
        area = wetted(task, r) if v["layout"] == domain.DEP else None
        cells.append(dict(**v, variant=variant(i), dep_wetted_m2=area))
        grids.extend(dict(**g, variant=variant(i)) for g in detail)
        edges.extend(dict(i=i, layout=v["layout"], block=v["block"], variant=variant(i), **e)
                     for e in analysis.edges(p, x))
    primary = cells[:len(PRIMARY)]
    families, pairs = survey.describe(primary, BLOCKS)
    trials, scores, results, decisions = evaluate(plan["frozen"], primary)
    effects = sensitivity(cells)
    report = dict(diagnostic_only=True, source=SOURCE, reused_calls=0, designs=len(PRIMARY),
                  exposure_calls=len(effects), frozen_sha256=plan["frozen_sha256"],
                  errors=[v["i"] for v in cells if v["status"] in ("missing", "error")],
                  families=families, gate_results=results, transfer=scores,
                  exposure_complete=sum(e["delta_Wh"] is not None for e in effects),
                  motor_thermal_rating_validated=False)
    return report, {"matrix.csv": cells, "grids.csv": grids, "pairs.csv": pairs,
                    "families.csv": families, "boundary.csv": edges, "transfer.csv": scores,
                    "predictions.csv": trials, "decisions.csv": decisions, "gate.csv": results, "exposure.csv": effects}
