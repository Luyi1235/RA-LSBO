"""Exploratory X-57 ranking probe. Run from a clone containing the Formal320 archive commit.

Usage: python experiments/x57_prefix_signal_review/run.py --output FRESH_DIRECTORY
The only inputs are settled rows from the original Git archive. No simulator is imported.
"""

import argparse
import csv
import gzip
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np


ARCHIVE = "fca0e5748b498bf40863374bd5318846ae784a13"
FOLDER = "results/x57-formal320-fresh-20261130-140519"
FIRST_PHASES = ["DER", "ICA", "climb_1", "climb_2", "cruise"]
ROOT = Path(__file__).resolve().parents[2]
CAP = 47000.0
sys.path.insert(0, str(ROOT))
from ra_lsbo.risk_core.mixed_gp import MixedGPSettings, MixedObservationGP
from ra_lsbo.risk_core.observations import OutputObservation


def ep_ranking(records, train, test, gram, interval):
    # Row IDs ONLY index the common design kernel. Use production EP settings
    # but not the production VAE. Rank by the probit argument to avoid saturation.
    class DesignGP(MixedObservationGP):
        def _kernel(self, left, right):
            i, j = left[:, 0].astype(int), right[:, 0].astype(int)
            return self.settings.signal_variance * gram[np.ix_(i, j)]

    observations = []
    for i in np.flatnonzero(train):
        r = records[i]
        g = r["observed"] / CAP - 1
        if r["complete"]:
            obs = OutputObservation("exact", r["key"], value=g)
        else:
            obs = OutputObservation("interval", r["key"], lower=g if interval else 0.,
                                    lower_inclusive=interval)
        observations.append(obs)
    settings = MixedGPSettings(signal_variance=.15**2, exact_noise=1e-4,
                               stable_tail_moments=True, max_sweeps=120)
    gp = DesignGP(np.flatnonzero(train)[:, None], observations, settings=settings)
    if not gp.diagnostics["converged"]:
        raise RuntimeError("Energy EP did not converge")
    post = gp.predict(np.flatnonzero(test)[:, None])
    return -post["mean"] / np.sqrt(np.maximum(post["variance"], 1e-12))


def blob(name):
    return subprocess.check_output(["git", "show", f"{ARCHIVE}:{FOLDER}/{name}"], cwd=ROOT)


def initial_record(row):
    feedback = row["feedback"]
    metrics = row["worker_result"]["metrics"]
    phases = metrics["mission_solver_segments"][:len(FIRST_PHASES)]
    if [s["segment"] for s in phases] != FIRST_PHASES or not all(s["converged"] for s in phases):
        raise ValueError("Missing common cruise prefix")
    if any(len(s["electrical_summary"]) != 1 for s in phases):
        raise ValueError("Unexpected battery bus count")
    cumulative = sum(s["electrical_summary"][0]["terminal_energy_Wh"] for s in phases)
    if feedback["completion"] is True:
        terminal = CAP * (1 + feedback["constraints"]["usable_energy"])
    elif feedback["outcome"] == "engineering_energy_stop":
        terminal = metrics["engineering_energy_stop"]["terminal_energy_lower_Wh"]
        if not terminal > CAP:
            raise ValueError("Invalid engineering stop")
    else:
        raise ValueError("Cannot determine terminal constraint label")
    return dict(seed=row["seed"], i=row["evaluation"], design=row["candidate"],
                key=row["candidate_id"], cruise=cumulative, observed=terminal,
                complete=feedback["completion"] is True, feasible=feedback["usable"],
                energy_ok=terminal <= CAP)


def read_archive():
    plan = json.loads(blob("run_plan.json"))
    assert plan["terminal_energy_cap_Wh"] == CAP and plan["initial_count"] == 32
    records, counts = [], Counter()
    best = {}
    for seed in plan["seeds"]:
        best[seed] = {}
    for seed in plan["seeds"]:
        for line in gzip.decompress(blob(f"calls_{seed}.jsonl.gz")).splitlines():
            row = json.loads(line)
            if "feedback" not in row:
                continue
            f = row["feedback"]
            assert row["seed"] == seed and row["charged"]
            counts["total"] += 1
            counts[f["outcome"]] += 1
            counts[f"completion_{f['completion']}"] += 1
            if f["usable"]:
                arm = row["arm"]
                objective = f["objective_Wh"]
                best[seed][arm] = min(best[seed].get(arm, np.inf), objective)
            if row["arm"] == "shared":
                records.append(initial_record(row))
            elif row["arm"] == "ra_lsbo_energy_interval":
                counts["ra_online"] += 1
                if row["evaluation"] > 64 and f["outcome"] == "completed_constraint_violation":
                    counts["ra_after64_complete_violations"] += 1
                    counts["ra_after64_stall_violations"] += int((f["constraints"]["stall_speed"] or 0) > 0)
                counts["ra_" + f["outcome"]] += 1
                counts["ra_stall_violations"] += int((f["constraints"]["stall_speed"] or 0) > 0)
    assert counts["total"] == plan["expected_calls"] == 8832
    assert len(records) == len({r["key"] for r in records}) == 192
    for seed in plan["seeds"]:
        assert sorted(r["i"] for r in records if r["seed"] == seed) == list(range(1, 33))
    assert all("shared" in row and len(row) == 6 for row in best.values())
    final = {seed: {arm: min(e, row["shared"]) for arm, e in row.items() if arm != "shared"}
             for seed, row in best.items()}
    shared = {}
    for n in (8, 16, 32):
        block = [r for r in records if r["i"] <= n]
        shared[n] = dict(completed=sum(r["complete"] for r in block),
                         energy_ok=sum(r["energy_ok"] for r in block),
                         feasible_by_seed={seed: sum(r["feasible"] for r in block if r["seed"] == seed)
                                           for seed in plan["seeds"]})
    return sorted(records, key=lambda r: (r["seed"], r["i"])), counts, shared, final


def kernel(records, train):
    def columns(kind):
        names = sorted(records[0]["design"][kind])
        return np.array([[r["design"][kind][key] for key in names] for r in records])
    continuous = columns("continuous")
    discrete = columns("discrete")
    # Ignore coordinates constant in training. No test statistics for scaling.
    sd = continuous[train].std(axis=0)
    variable = sd > 1e-7
    x = (continuous[:, variable] - continuous[train][:, variable].mean(axis=0)) / sd[variable]
    dist = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=2) / len(sd)
    hamming = (discrete[:, None, :] != discrete[None, :, :]).mean(axis=2)
    return np.exp(-0.5 * (dist + hamming))


def auc(truth, scores):
    if truth.all() or not truth.any():
        return None
    diff = scores[truth, None] - scores[None, ~truth]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def probe(records):
    seeds = np.array([r["seed"] for r in records])
    index = np.array([r["i"] for r in records])
    layout = np.array([r["design"]["discrete"]["prop_layout"] for r in records])
    labels = {key: np.array([r[key] for r in records], bool) for key in ("energy_ok", "feasible")}
    # Observed terminal/prefix energy is a ranking surrogate only. A stopped row
    # is never assigned a full mission objective. None of these arms reproduces EP.
    outputs = dict(sign=labels["energy_ok"].astype(float),
                   observed_discharge=-np.array([r["observed"] for r in records]),
                   cruise_discharge=-np.array([r["cruise"] for r in records]))
    outputs.update(complete_only_cruise=outputs["cruise_discharge"], ep_sign=None, ep_interval=None)
    complete = np.array([r["complete"] for r in records])
    for n in (8, 16, 32):
        for seed in np.unique(seeds):
            train = (seeds == seed) & (index <= n)
            test = seeds != seed
            k = kernel(records, train)
            for method, target in outputs.items():
                if target is None:
                    scores = ep_ranking(records, train, test, k, method == "ep_interval")
                else:
                    fit = train & complete if method == "complete_only_cruise" else train
                    matrix = k[fit][:, fit] + 0.1 * np.eye(fit.sum())
                    y = target[fit]
                    scores = (k[test][:, fit] @ np.linalg.solve(matrix, y - y.mean())
                              if len(y) else np.zeros(test.sum()))
                assert np.isfinite(scores).all()
                for group in ("all", "leading_edge_distributed", "wingtip"):
                    mask = np.ones(test.sum(), bool) if group == "all" else layout[test] == group
                    row = dict(n=n, train_seed=int(seed), method=method, group=group, heldout=int(mask.sum()))
                    for field, values in labels.items():
                        truth = values[test][mask]
                        row[field + "_auc"] = auc(truth, scores[mask])
                    yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    records, counts, shared, final = read_archive()
    results = list(probe(records))
    output.mkdir(exist_ok=False, parents=True)
    with (output / "by_seed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for n in (8, 16, 32):
        for group in ("all", "leading_edge_distributed", "wingtip"):
            for method in sorted({r["method"] for r in results}):
                rows = [r for r in results if r["n"] == n and r["group"] == group and r["method"] == method]
                print(n, group, method, *(round(np.mean([r[key] for r in rows]), 4)
                                          for key in ("energy_ok_auc", "feasible_auc")))
    print(counts)
    (output / "counts.json").write_text(json.dumps(dict(archive=ARCHIVE, counts=counts, shared=shared, best_Wh=final),
                                                 indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
