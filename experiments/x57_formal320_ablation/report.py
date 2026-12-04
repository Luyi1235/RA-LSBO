"""Export paired checkpoints and paper plots after the physical ablation run."""

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.x57_formal320_ablation import preflight
from experiments.x57_five_method_paper import run as formal
from experiments.x57_five_method_paper.durable import read

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def incumbent(history):
    values = [row["feedback"]["objective_Wh"] if row["feedback"]["usable"] else np.inf for row in history]
    best = np.minimum.accumulate(values)
    hits = np.flatnonzero(best <= 47500)
    return best, (int(hits[0] + 1) if hits.size else None)


def load_paths(batch, archived):
    paths = {}
    target_positions = {}
    for seed, history in archived.items():
        for arm, end in {formal.RA: 320, **preflight.ENDS}.items():
            if arm == formal.RA:
                rows = history
            else:
                rows = list(history[:32])
                for step in range(33, end + 1):
                    row = read(batch / "tasks" / str(seed) / arm / f"{step:03d}" / "settled.json")
                    preflight.require((row["seed"], row["arm"], row["evaluation"], row["charged"])
                                      == (seed, arm, step, True)
                                      and row["feedback"]["outcome"] != "infrastructure_error",
                                      f"Invalid ablation settlement {seed}/{arm}/{step}")
                    rows.append(row)
            paths[seed, arm], target_positions[seed, arm] = incumbent(rows)
    return paths, target_positions


def export(batch, archived):
    paths, target_positions = load_paths(batch, archived)
    contrasts = []
    summaries = []
    curve_rows = []
    colors = {formal.RA: "#3558B8", "no_partial_energy": "#A83F73",
              "no_cross_branch_completion": "#C45B31", "no_risk_head": "#137B60"}
    labels = {formal.RA: "Full RA-LSBO", "no_partial_energy": "No partial energy",
              "no_cross_branch_completion": "No cross-branch completion", "no_risk_head": "No risk head"}
    for step in (48, 64, 128, 320):
        table = []
        for arm, end in preflight.ENDS.items():
            if step > end:
                continue
            deltas = []
            for seed in formal.SEEDS:
                ra = float(paths[seed, formal.RA][step - 1])
                variant = float(paths[seed, arm][step - 1])
                change = variant - ra
                deltas.append(change)
                hit = target_positions[seed, arm]
                ra_hit = target_positions[seed, formal.RA]
                table.append(dict(seed=seed, arm=arm, evaluation=step, ra_best_Wh=ra,
                                  variant_best_Wh=variant, delta_Wh=change,
                                  first_target_variant=hit if hit and hit <= step else None,
                                  first_target_ra=ra_hit if ra_hit and ra_hit <= step else None,
                                  shared_target=bool(ra_hit and ra_hit <= 32)))
            summaries.append(dict(arm=arm, evaluation=step, mean_delta_Wh=float(np.mean(deltas)),
                                  ra_wins=sum(v > 0 for v in deltas), ties=sum(v == 0 for v in deltas),
                                  ra_losses=sum(v < 0 for v in deltas)))
        write_csv(batch / f"paired_{step}.csv", table)
        contrasts.extend(table)
    write_csv(batch / "paired_summary.csv", summaries)
    fig, ax = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    for arm, end in {formal.RA: 320, **preflight.ENDS}.items():
        steps = np.arange(32, end + 1)
        values = np.stack([paths[seed, arm][31:] for seed in formal.SEEDS])
        mean = values.mean(0)
        q1, q3 = np.quantile(values, [.25, .75], axis=0)
        ax.step(steps, mean / 1000, where="post", label=labels[arm], color=colors[arm])
        ax.fill_between(steps, q1 / 1000, q3 / 1000, step="post", color=colors[arm], alpha=.13)
        for i, step in enumerate(steps):
            curve_rows.append(dict(evaluation=step, arm=arm, mean_Wh=mean[i], q1_Wh=q1[i],
                                   q3_Wh=q3[i], **{str(s): values[j, i] for j, s in enumerate(formal.SEEDS)}))
    ax.set(xlabel="Cumulative evaluations", ylabel="Best feasible energy (kWh)")
    ax.legend(frameon=False)
    save(fig, batch, "convergence")
    write_csv(batch / "convergence.csv", curve_rows)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True, layout="constrained")
    points = []
    for ax, arm in zip(axes, preflight.ENDS):
        selected = [r for r in contrasts if r["arm"] == arm and r["evaluation"] == 128]
        points.extend(selected)
        ax.axhline(0, color="#888888", lw=.8)
        ax.scatter(range(6), [row["delta_Wh"] for row in selected], color=colors[arm])
        ax.set(title=labels[arm], xticks=range(6), xticklabels=[str(row["seed"]) for row in selected])
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
    axes[0].set_ylabel("Variant minus full RA-LSBO (Wh)")
    fig.supxlabel("Seed at evaluation 128")
    save(fig, batch, "paired_deltas")
    write_csv(batch / "paired_deltas.csv", points)


def save(fig, batch, name):
    fig.savefig(batch / f"{name}.pdf")
    fig.savefig(batch / f"{name}.png", dpi=350)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--archive", type=Path, default=formal.WORKSPACE / "archives/ra-lsbo-paper-main" /
                        f"{preflight.RUN_NAME}-fca0e574.zip")
    args = parser.parse_args()
    _, archived = preflight.load_archive(args.archive)
    export(args.batch, archived)


if __name__ == "__main__":
    main()
