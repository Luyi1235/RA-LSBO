"""Standalone checks using the actual frozen empirical formula, with no solver import."""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from experiments.x57_case_c_payload.mass import BASE_KG, LOADS, require, sizing_function, ledger

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT / "runs/compact_mda_20261021T081006Z_20eb608d/qualification_recovered_20261025/frozen_base"
ROSTER = HERE.parent / "x57_case_c_qualification/roster.json"
PHYSICAL = Path("D:/RA-LSBO/x57-qualification-v1-final/physical-base")


def checked(path, sha):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == sha, "Changed input: " + str(path))
    return data


def inputs():
    plan = json.loads(checked(ROSTER, "d18ac5ae96f19b64d6c2fad5c07187a8f2c807694348c56a778c1513bf55449f"))
    refs = json.loads(checked(HERE / "reference.json", "74774e05755c340953eb85086a55ce74d7ca79a12adbe3b15e135ea0533dd246"))
    config = checked(HERE / "config.json", "9a57d3ecca61d3dec38f8bc052606595dec60189c42a67fbb85be131ba74fac6")
    require(hashlib.sha256(config.replace(b"\n", b"\r\n")).hexdigest() == plan["config_sha256"], "Config identity")
    return plan["designs"], refs, json.loads(config)


def frozen_equations(base):
    src = checked(base / "problems/x57/model/Procedure.py",
                  "1b8bea677aef39bf6e78c2f278ec490c827c80f33024c2b59350d1d41243e449")
    nodes = ast.parse(src).body
    names = {"_torenbeek_raw", "_calibrate_torenbeek", "_compute_wing_mass_torenbeek"}
    selected = [n for n in nodes if (isinstance(n, ast.FunctionDef) and n.name in names) or
                (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and
                 n.targets[0].id in {"_REF", "_FIXED_MASS", "_TORENBEEK_C"})]
    scope = dict(math=math, np=np, Units=NS(deg=math.pi / 180))
    exec(compile(ast.Module(body=selected, type_ignores=[]), "frozen_mass", "exec"), scope)
    return scope["_compute_wing_mass_torenbeek"]


def wing_model(c):
    # Retain legacy angle conventions exactly for parity, including v49 dihedral.
    return NS(aspect_ratio=c["aspect_ratio"], areas=NS(reference=c["wing_area"]),
              taper=c["taper_ratio"], thickness_to_chord=c["thickness_to_chord"],
              sweeps=NS(quarter_chord=c["quarter_chord_sweep"]),
              segments=[NS(dihedral_outboard=math.radians(c["dihedral"]))])


def preflight(base=FROZEN):
    original = frozen_equations(base)
    roster, refs, config = inputs()
    records = []
    for point in roster:
        ref = refs[point["task_id"]]
        require(point["candidate_id"] == ref["candidate_id"], "Design mismatch")
        wing = wing_model(point["candidate"]["continuous"])
        masses = {k: ledger(float(sizing_function(original, a)(wing)), a, d)
                  for k, (a, d) in LOADS.items()}
        err = abs(masses["control"]["mission_kg"] - ref["mass_kg"])
        require(err < 1e-6, f"Control mismatch {point['task_id']}: {err:.9f} kg")
        n, h = masses["normal"], masses["heavy"]
        require(n["wing_kg"] == h["wing_kg"] and n["design_mass_kg"] == h["mission_kg"]
                and n["mission_kg"] < h["mission_kg"], "Pair mass identity")
        records.append(dict(task_id=point["task_id"], control_error_kg=err,
                            change_in_wing_kg=n["wing_kg"]-masses["control"]["wing_kg"], **masses))
    require(len({row["task_id"] for row in records}) == 24, "Roster size")
    return records
