"""P0.3 paired sensitivity of the two explicit auxiliary installation assumptions."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

from ra_lsbo.budget import digest
from ra_lsbo.x57_energy_stop import MISSION_SEGMENTS, prefix_energy
from . import allocation, recheck
from .domain import DUAL, expected, mass, stopped_area

require = mass.require
SOURCE = "9547f836b89c37ef26b885cbd42a0d798d952d4b"
FOLDER = "x57-arch-b-allocation-8a59299f38-n12"
LEDGER = "a932f31900172b160c4434a15aae3c59ccc401007e89bc55e85bf01cc6d332a5"
SETTINGS = "f051bfb7e8c44903427aca621c42cd64e92430aa93772c7a1df0c2398d94178b"
ANCHORS = (1, 2, 7, 8)
# m and d denote retained auxiliary mass and explicit folded-rotor drag.
CELLS = [(i, m, d) for i in ANCHORS for m, d in ((0, 1), (1, 0), (0, 0))]
SPEC = dict(source=SOURCE, ledger_sha256=LEDGER, anchors=ANCHORS, cells=CELLS,
            fields=["P02_index", "retain_lift_mass", "retain_folded_drag"],
            diagnostic_only=True, reference="archived m1d1", wing="resize at applied mass")


def load(home):
    path = Path(home)/"runs"/FOLDER[:-4]/FOLDER/"calls.jsonl.gz"
    if path.exists():
        return path.read_bytes()
    return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[2]),
                                    "cat-file", "blob", SOURCE+":results/"+FOLDER+"/calls.jsonl.gz"])


def matrix(plan, p, anchor):
    original = allocation.matrix(p, anchor)
    settings = {k: plan[k] for k in ("config", "assumptions", "section_tc", "variables")}
    settings["rosters"] = {"0": dict(points=original)}
    require(digest(settings) == SETTINGS, "Changed P0.2 configuration or designs")
    return [original[i-1] for i, _, _ in CELLS]


def task_for(task, i):
    anchor, m, d = CELLS[i-1]
    require(task["mode"] == "arch_B" and task["point"]["discrete"]["prop_layout"] == DUAL
            and task["key"] == f"0/shared/{i:03d}", "Invalid cost probe")
    return dict(task, cost_probe=dict(anchor=anchor, retain_mass=m, retain_drag=d))


def controls(plan, p, data):
    require(plan["stage"] in ("cost", "nacelle") and plan["case"] == "B" and
            hashlib.sha256(data).hexdigest() == LEDGER, "Wrong P0.2 archive")
    rows = list(map(json.loads, gzip.decompress(data).splitlines()))
    require(len(rows) == 12, "Incomplete P0.2 ledger")
    controls = {}
    for j, (i, _, _) in enumerate(CELLS):
        r = rows[i-1]
        point = plan["rosters"]["0"]["points"][j]
        t = p.request(dict(candidate=point), plan["code"], 0, "shared", i)
        require(r["candidate"] == point and r["candidate_id"] == t["candidate_id"]
                and r["call_id"] == t["key"] and r["evaluation"] == i
                and r["precheck"] == t["precheck"] and r["payload_kg"] == 41
                and r["worker_result"]["metrics"]["mission_profile"] == plan["config"]["mission"]
                and recheck.same_masses(r["hardware"]["mass"], t["installed"])
                and r["feedback"]["completion"] is True, "Mismatched cost reference")
        ledger = expected(p.base, t)[t["design"]][t["mode"]]
        require(all(abs(r["mass"][k]-v) < 1e-6 for k,v in ledger.items()), "Changed mass model")
        measure(r, i, 1, 1)
        controls[i] = r
    return controls


def measure(row, anchor, m, d):
    point = row["candidate"]
    f = row["feedback"]
    metrics = row["worker_result"]["metrics"]
    total, segments = prefix_energy(metrics.get("mission_solver_segments", []))
    done = f["completion"] is True
    hardware = row["hardware"]["mass"]
    kg = sum(hardware["lift"].values())
    applied = hardware["delta_kg"] - (1-m)*kg
    require(abs(row["mass"]["propulsion_delta_kg"]-applied) < 1e-6, "Mass treatment mismatch")
    area = stopped_area(point) * d
    phases = row["hardware"]["phases"]
    require([v["segment"] for v in phases] == list(MISSION_SEGMENTS[:len(phases)]),
            "Unexpected drive schedule")
    for phase in phases:
        active = phase["segment"] in ("DER", "ICA")
        require(abs(phase["residual_CdA_m2"]-(0. if active else area)) < 1e-10 and
                (phase["mean_auxiliary_W"] > 0 if active else phase["mean_auxiliary_W"] == 0),
                "Drag or power treatment mismatch")
    energy = {}
    if done:
        require(len(segments) == len(MISSION_SEGMENTS) == len(row["hardware"]["phases"])
                and abs(total-metrics["terminal_energy_Wh"]) < 1e-5, "Incomplete energy ledger")
        energy = {s["segment"]: s["terminal_energy_Wh"] for s in segments}
    return dict(anchor=anchor, cell=f"m{m}d{d}", source="P0.2" if m and d else "P0.3",
                evaluation=row["evaluation"], area_m2=point["continuous"]["wing_area"],
                count=point["discrete"]["lift_count"], outcome=f["outcome"],
                aux_applied_kg=m*kg, folded_CdA_m2=area, wing_kg=row["mass"]["wing_kg"],
                mission_kg=row["mass"]["mission_kg"], stored_Wh=f["objective_Wh"] if done else None,
                terminal_Wh=total if done else None, final_soc=metrics.get("final_soc") if done else None,
                stop_lower_Wh=metrics.get("engineering_energy_stop", {}).get("terminal_energy_lower_Wh"),
                active_Wh=math.fsum(energy[k] for k in ("DER", "ICA")) if done else None,
                stopped_Wh=math.fsum(energy[k] for k in MISSION_SEGMENTS[2:]) if done else None,
                **{k+"_Wh": energy.get(k) for k in MISSION_SEGMENTS})


def contrast(values):
    """Average each marginal effect over both settings of the other factor."""
    full, drag, mass_only, neither = values
    keys = ("full_minus_neither", "mass_effect", "drag_effect", "interaction")
    if None in values:
        return dict.fromkeys(keys)
    require(all(math.isfinite(v) for v in values), "Invalid contrast")
    return dict(zip(keys, (full-neither, ((full-drag)+(mass_only-neither))/2,
                           ((full-mass_only)+(drag-neither))/2, full-drag-mass_only+neither)))


def summarize(controls, rows):
    require(len(rows) == len(CELLS) and set(controls) == set(ANCHORS), "Incomplete cost matrix")
    blocks = {i: [measure(controls[i], i, 1, 1)] for i in ANCHORS}
    for j, (r, (i, m, d)) in enumerate(zip(rows, CELLS), 1):
        require(r["evaluation"] == j and r["candidate_id"] == controls[i]["candidate_id"]
                and r["cost_probe"] == dict(anchor=i, retain_mass=m, retain_drag=d),
                "Incorrect paired assignment")
        blocks[i].append(measure(r, i, m, d))
    effects = []
    for i, block in blocks.items():
        for name in ("stored_Wh", "terminal_Wh", "active_Wh", "stopped_Wh",
                     *(k+"_Wh" for k in MISSION_SEGMENTS)):
            effects.append(dict(anchor=i, metric=name, **contrast([v[name] for v in block])))
    stored = [r for r in effects if r["metric"] == "stored_Wh"]
    report = dict(diagnostic_only=True, reused_calls=len(controls), source=SOURCE,
                  complete_blocks=sum(r["mass_effect"] is not None for r in stored),
                  stored_effects=stored)
    return report, {"cells.csv": [r for block in blocks.values() for r in block],
                    "effects.csv": effects}
