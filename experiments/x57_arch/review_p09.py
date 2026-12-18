"""Read-only replay and exploratory transfer diagnostics. No solver dispatch or optimizer feedback."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import io
from itertools import permutations
import json
from math import isclose
from pathlib import Path
from statistics import mean, median
import subprocess

import numpy as np

from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.budget import digest
from . import atlas, recheck, run, validation

require = atlas.require
ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = {
    48: ("validation", "f3846d1840c27f71e584ef77bf29ec5be4052d32",
         "e519364776ec392bf630c9102165215ed37b60d29e9bc7d4a246be09a54789c3"),
    648: ("atlas", "b8b61b0e4e07a7fb434a0d679a375e916f88ebc4",
          "a66c868d31f882a4c3ff54be8da91a48d93fcb5f954234fc2524666bbfd254e1")}
TIP, DEP, DUAL = atlas.LAYOUTS


def archive(n, root):
    stage, sha, signature = ARCHIVES[n]
    folder = f"x57-arch-b-{stage}-098cee2ca1-n{n}"
    return read_archive(n, root, folder, sha, signature)


def read_archive(n, root, folder, sha, signature):
    def read(name):
        path = root/folder/name
        if path.exists():
            return path.read_bytes()
        return subprocess.check_output(["git", "-C", str(ROOT), "cat-file", "blob",
                                        f"{sha}:results/{folder}/{name}"])
    manifest = read("SHA256SUMS.txt")
    require(sha256(manifest).hexdigest() == signature, "Unexpected archive manifest")
    files = {}
    for line in manifest.decode().splitlines():
        wanted, name = line.split()
        files[name] = read(name)
        require(sha256(files[name]).hexdigest() == wanted, "Invalid file "+name)
    with gzip.open(io.BytesIO(files.pop("calls.jsonl.gz"))) as stream:
        rows = list(map(json.loads, stream))
    plan, report = [json.loads(files[k+".json"]) for k in ("plan", "report")]
    require(len(rows) == report["new_calls"] == n and not report["errors"]
            and [r["call_id"] for r in rows] == [f"0/shared/{i:03d}" for i in range(1, n+1)],
            "Broken call sequence")
    peak = max(sum(x["started_at_utc"] <= r["started_at_utc"] < x["finished_at_utc"]
                   for x in rows) for r in rows)
    require(peak == report["peak"] <= 12, "Concurrency discrepancy")
    for r in rows:
        f, m = r["feedback"], r["worker_result"]["metrics"]
        require(r["charged"] and r["score"] is None and f["optimization_loss"] is None, "Feedback changed")
        if f["completion"]:
            terminal = sum(s["electrical_summary"][0]["terminal_energy_Wh"]
                           for s in m["mission_solver_segments"])
            require(abs(terminal-m["terminal_energy_Wh"]) < 1.e-6 and
                    abs(r["kg_per_kWh"]-1000*r["payload_kg"]/m["mission_depletion_Wh"]) < 1.e-9,
                    "Energy discrepancy")
        else:
            require(m["engineering_energy_stop"]["terminal_energy_lower_Wh"] > 47000
                    and r["kg_per_kWh"] is None, "Invalid stop")
    return files, rows, plan, report


def compare_tables(files, tables):
    for name, values in tables.items():
        data = list(csv.DictReader(io.StringIO(files[name].decode())))
        require(len(data) == len(values), "Wrong row count in "+name)
        for stored, replay in zip(data, values):
            require(stored.keys() == replay.keys(), "Changed columns in "+name)
            for key, x in replay.items():
                ok = (isclose(x, float(stored[key]), abs_tol=1.e-8, rel_tol=1.e-12)
                      if isinstance(x, float) else stored[key] == ("" if x is None else str(x)))
                require(ok, "Replay mismatch in "+name+" "+key)


def replay08(p, root):
    files, rows, plan, report = archive(48, root)
    require(digest(plan["validation"]) == digest(validation.SPEC), "Changed P0.8 protocol")
    plan["validation"] = validation.SPEC  # Restore tuples serialized as JSON arrays.
    result, tables = validation.summarize(plan, p, rows)
    require(result["gate_results"] == report["gate_results"], "Gate mismatch")
    compare_tables(files, {**tables, **recheck.diagnostics(rows)})
    effects = tables["exposure.csv"]
    return dict(gate=result["gate_results"], exposure_delta_Wh=mean(v["delta_Wh"] for v in effects),
                nominal_minus_tip_Wh=mean(v["nominal_minus_tip_Wh"] for v in effects),
                full_minus_tip_Wh=mean(v["full_minus_tip_Wh"] for v in effects),
                full_minus_dual_Wh=mean(v["full_minus_dual_Wh"] for v in effects),
                both_tip=sum(v["tip_screened"] and v["full_screened"] for v in effects),
                both_dual=sum(v["dual_screened"] and v["full_screened"] for v in effects))


def replay09(p, root):
    files, rows, plan, report = archive(648, root)
    cells, grids, edges = atlas.observe(plan, p, rows)
    for cell, row in zip(cells, rows):
        # Python 3.12 changed float sum. Reproduce the workstation's sequential 3.9
        # addition in domain.installed order, independent of sorted JSON keys.
        lift = row["hardware"]["mass"]["lift"]
        if lift:
            mass = lift["motor_kg"] + lift["mount_controller_kg"] + lift["propeller_kg"] + lift["cable_kg"]
            require(abs(mass-cell["aux_installed_kg"]) < 1.e-10, "Changed auxiliary mass")
            cell["aux_installed_kg"] = mass
    choice, ranking = atlas.select(cells[:504])
    lock = report["decision"]
    pool = {(v["block"], v["layout"], v["variant"]): v for v in plan["confirmation_pool"]}
    selected = [pool[k, f, v] for k in range(73, 89) for f in atlas.LAYOUTS for v in choice[f]]
    require(lock == plan["decision"] and lock["chosen"] == choice
            and digest(cells[:504]) == lock["training_sha256"]
            and digest(selected) == lock["roster_sha256"]
            and [v["candidate"] for v in selected] == [r["candidate"] for r in rows[504:]],
            "Confirmation split changed")
    competition, contrasts = atlas.compare(cells)
    held = atlas.confirm(cells, choice)
    compare_tables(files, {"matrix.csv": cells, "grids.csv": grids, "boundary.csv": edges,
                           "families.csv": atlas.summary(cells), "competition.csv": competition,
                           "contrasts.csv": contrasts, "selection.csv": ranking, "holdout.csv": held,
                           **recheck.diagnostics(rows)})
    return rows, cells, held


def features(v):
    winglet = v["has_winglet"] == "yes"
    return [1., v["payload_kg"], v["wing_area"], v["aspect_ratio"], v["taper_ratio"],
            v["quarter_chord_sweep"], v["root_twist"], v["tip_twist"], v["dihedral"],
            v["kink_progress"], winglet, winglet*v["winglet_fraction"], winglet*v["winglet_cant_angle"],
            *(v["wing_airfoil"] == foil for foil in atlas.FOILS)]


def transfer(cells):
    """Exploratory only. Paired complete observations, reference configuration, known source."""
    by = {(v["block"], v["layout"]): v for v in cells if v["variant"] == "ref"}
    require(len(by) == 88*3, "Missing reference rows")
    results = []
    for source, target in permutations(atlas.LAYOUTS, 2):
        for metric in ("stored_Wh", "margin_mps"):
            pairs = [(by[k, source], by[k, target]) for k in range(1, 89)
                     if all(by[k, f][metric] is not None for f in (source, target))]
            train = [(x, y) for x, y in pairs if y["block"] <= 72]
            test = [(x, y) for x, y in pairs if y["block"] > 72]
            require(not {x["coordinate"] for x, _ in train} & {x["coordinate"] for x, _ in test},
                    "Repeated wing across split")
            X = [features(y) for _, y in train]
            beta, _, rank, _ = np.linalg.lstsq(X, [y[metric] for _, y in train], rcond=None)
            require(rank == len(X[0]), "Singular fit")
            offset = mean(y[metric]-x[metric] for x, y in train)
            errors = []
            for x, y in test:
                local, shared, true = float(np.dot(features(y), beta)), x[metric]+offset, y[metric]
                errors.append((abs(local-true), abs(shared-true), true < 0 <= local, true < 0 <= shared))
            results.append(dict(source=source, target=target, metric=metric, n_train=len(train),
                                n_test=len(test), omitted=16-len(test), local_mae=mean(e[0] for e in errors),
                                shared_mae=mean(e[1] for e in errors), worse=sum(e[1] > e[0] for e in errors),
                                local_false_pass=sum(e[2] for e in errors) if metric == "margin_mps" else None,
                                shared_false_pass=sum(e[3] for e in errors) if metric == "margin_mps" else None))
    return results


def analyze(rows, cells, held):
    base = cells[:216]
    ref = {(v["block"], v["layout"]): v for v in base}
    map_counts = Counter(tuple(f for f in atlas.LAYOUTS if ref[k, f]["screened"]) for k in range(1, 73))
    def energy(k, f):
        r = rows[ref[k, f]["i"]-1]
        return {s["segment"]: s["electrical_summary"][0]["terminal_energy_Wh"]
                for s in r["worker_result"]["metrics"]["mission_solver_segments"]}
    blocks = [k for k in range(1, 73) if all(ref[k, f]["stored_Wh"] is not None for f in atlas.LAYOUTS)]
    gaps = {tag: mean(energy(k, DUAL)[tag]-energy(k, DEP)[tag] for k in blocks)
            for tag in energy(blocks[0], DUAL)}
    winners, holdout = {}, []
    for f in atlas.LAYOUTS:
        winner = atlas.best([v for v in cells if v["layout"] == f])
        winners[f] = {k: winner[k] for k in ("i", "variant", "payload_kg", "wing_area", "aspect_ratio",
                                             "kg_per_kWh", "margin_mps", "final_soc")}
        for role in ("reference", "coverage", "efficiency"):
            subset = [v for v in held if v["role"] == role and v["layout"] == f]
            valid = [v["gap_pct"] for v in subset if v["screened"]]
            holdout.append(dict(layout=f, role=role, variant=subset[0]["variant"], passed=len(valid),
                                wins=valid.count(0.), median_gap_pct=median(valid) if valid else None,
                                within_3=sum(v["within_03"] for v in subset)))
    return dict(outcomes=dict(Counter(v["outcome"] for v in cells)), winners=winners, holdout=holdout,
                feasible_sets={"|".join(k) or "none": v for k, v in map_counts.items()},
                complete_triples=len(blocks), dual_minus_dep_terminal_Wh_by_segment=gaps,
                exploratory_transfer=transfer(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    root = parser.parse_args().results
    p = run.Problem(FROZEN, "unused")
    result = {"P08": replay08(p, root), "P09": analyze(*replay09(p, root))}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
