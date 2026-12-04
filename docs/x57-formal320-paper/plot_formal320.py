"""Rebuild the X-57 Formal320 paper figures from the archived settlements."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


ARCHIVE = "x57-formal320-fresh-20261130-140519"
SEEDS = (104729, 130363, 155921, 196613, 230003, 262147)
CHECKPOINTS = (32, 48, 64, 128, 256, 320)
INITIAL, BUDGET, TARGET_WH = 32, 320, 47500
METHODS = {
    "ra_lsbo_energy_interval": ("RA-LSBO", "#3558B8", "-", "o"),
    "logcei_screened_online": ("LogCEI", "#A83F73", "-.", "^"),
    "scbo_screened_online": ("SCBO", "#C45B31", "--", "s"),
    "random_search": ("Random Search", "#5D6574", ":", "v"),
    "mixed_variable_ga": ("Mixed-variable GA", "#137B60", (0, (6, 2, 1, 2, 1, 2)), "D"),
}
RA = next(iter(METHODS))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_settlements(source):
    plan = json.loads((source / "run_plan.json").read_bytes())
    require(
        (tuple(plan["seeds"]), set(plan["arms"]), plan["initial_count"],
         plan["target_Wh"], plan["distance_nmi"])
        == (SEEDS, set(METHODS), INITIAL, TARGET_WH, 47.5),
        "Unexpected Formal320 run plan",
    )
    settlements = {}
    for seed in SEEDS:
        with gzip.open(source / f"calls_{seed}.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["event"] != "settled":
                    continue
                arm, step = row["arm"], row["evaluation"]
                slot = (seed, arm, step)
                valid_step = (1 <= step <= INITIAL if arm == "shared"
                              else arm in METHODS and INITIAL < step <= BUDGET)
                require(row["seed"] == seed and valid_step and row["charged"] is True,
                        f"Unexpected or uncharged settlement: {slot}")
                require(slot not in settlements, f"Duplicate settlement: {slot}")
                feedback = row["feedback"]
                require(feedback["outcome"] != "infrastructure_error",
                        f"Infrastructure error in settlement: {slot}")
                value = feedback["objective_Wh"] if feedback["usable"] else np.inf
                require(not feedback["usable"] or
                        (feedback["objective_kind"] == "exact" and np.isfinite(value)),
                        f"Missing exact feasible energy: {slot}")
                settlements[slot] = (value, row["candidate_id"])
    count = len(SEEDS) * (INITIAL + len(METHODS) * (BUDGET - INITIAL))
    require(len(settlements) == count, f"Expected {count} unique settlements")
    return settlements


def first_hit(mask, candidates):
    hits = np.flatnonzero(mask)
    if hits.size:
        return str(hits[0] + 1), candidates[hits[0]]
    return "", ""


def rebuild_and_verify(source, settlements):
    expected_keys = {(seed, arm) for seed in SEEDS for arm in METHODS}
    tables = {}
    for step in CHECKPOINTS:
        with (source / f"paired_{step}.csv").open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        table = {(int(row["seed"]), row["arm"]): row for row in rows}
        require(len(rows) == len(expected_keys) and table.keys() == expected_keys,
                f"Unexpected seed/method rows in paired_{step}.csv")
        tables[step] = table

    incumbent = {}
    for arm in METHODS:
        seed_paths = []
        for seed in SEEDS:
            rows = [settlements[seed, "shared" if step <= INITIAL else arm, step]
                    for step in range(1, BUDGET + 1)]
            energies, candidates = zip(*rows)
            energies = np.asarray(energies)
            best = np.minimum.accumulate(energies)
            initial_feasible = np.isfinite(energies[:INITIAL]).sum()
            for step, table in tables.items():
                row = table[seed, arm]
                actual = best[step - 1]
                archived = float(row["best_Wh"]) if row["best_Wh"] else np.inf
                first_feasible = first_hit(np.isfinite(energies[:step]), candidates)
                first_target = first_hit(energies[:step] <= TARGET_WH, candidates)
                require(
                    int(row["available"]) == step
                    and int(row["initial_feasible"]) == initial_feasible
                    and actual == archived
                    and (row["first_feasible"], row["first_feasible_id"]) == first_feasible
                    and (row["first_target"], row["first_target_id"]) == first_target,
                    f"paired_{step}.csv disagrees with the ledger for {seed}/{arm}",
                )
            seed_paths.append(best[INITIAL - 1:])
        incumbent[arm] = np.stack(seed_paths)
        require(np.isfinite(incumbent[arm]).all(), f"Nonfinite incumbent for {arm}")
        require(np.count_nonzero(incumbent[arm][:, 0] <= TARGET_WH) == 4,
                f"Expected 4/6 shared seeds at target for {arm}")
    return incumbent


def write_csv(output, filename, header, rows):
    with (output / (filename + ".csv")).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def configure_style(font_dir):
    if font_dir:
        for path in sorted(font_dir.glob("texgyreheros-*.ttf")):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["TeX Gyre Heros", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.linewidth": .7,
        "axes.axisbelow": True,
        "axes.labelcolor": "#232832",
        "text.color": "#232832",
        "xtick.color": "#333945",
        "ytick.color": "#333945",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight", pad_inches=.09)
    fig.savefig(output / (name + ".png"), dpi=400, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


def line_style(arm):
    label, color, dash, marker = METHODS[arm]
    return dict(label=label, color=color, linestyle=dash, marker=marker,
                lw=2.0 if arm == RA else 1.45, ms=4, zorder=5 if arm == RA else 3)


def budget_axis(ax):
    ax.set(xlim=(32, 320), xticks=[32, 64, 128, 192, 256, 320],
           xlabel="Cumulative evaluations per method")
    ax.grid(axis="y", color="#DFE3E9", lw=.55)


def convergence(output, steps, incumbent):
    name = "01_best_feasible_energy"
    fig, ax = plt.subplots(figsize=(6.9, 3.65), layout="constrained")
    budget_axis(ax)
    ax.set_ylabel("Best feasible energy (kWh)")
    for step in (64, 128, 320):
        ax.axvline(step, color="#8A91A0", lw=.75, alpha=.65, linestyle="--", clip_on=False)
    rows = []
    for arm, values in incumbent.items():
        mean = values.mean(axis=0)
        q1, q3 = np.quantile(values, [.25, .75], axis=0)
        style = line_style(arm)
        ax.fill_between(steps, q1 / 1000, q3 / 1000, color=style["color"], alpha=.12, step="post")
        ax.step(steps, mean / 1000, where="post", markevery=[32, 96, 288],
                clip_on=False, **style)
        for col, step in enumerate(steps):
            rows.append((step, arm, METHODS[arm][0], mean[col], q1[col], q3[col], *values[:, col]))
    write_csv(output, name, ["evaluation", "arm", "method", "mean_Wh", "q1_Wh", "q3_Wh",
                             *(f"seed_{seed}_Wh" for seed in SEEDS)], rows)
    ax.legend(loc="upper right", ncols=2, columnspacing=1, fontsize=8.3,
              title="Mean and Q1-Q3 across 6 seeds", title_fontsize=8.3)
    save(fig, output, name)


def paired_budgets(output, incumbent):
    name = "02_paired_ra128_vs_baselines320"
    arms = list(METHODS)
    budgets = {arm: 128 if arm == RA else BUDGET for arm in arms}
    best = {arm: incumbent[arm][:, budgets[arm] - INITIAL] for arm in arms}
    lo, hi = min(v.min() for v in best.values()), max(v.max() for v in best.values())
    fig, axes = plt.subplots(2, 3, figsize=(8.5, 3.65), sharex=True, sharey=True,
                             layout="constrained")
    rows = []
    for i, (ax, seed) in enumerate(zip(axes.flat, SEEDS)):
        ref = best[RA][i]
        ax.set_title(f"Seed {seed}", loc="left", fontweight="bold")
        ax.set(xlim=((lo - 300) / 1000, (hi + 300) / 1000),
               ylim=(len(arms) - .5, -.5), yticks=range(len(arms)),
               yticklabels=[f"{METHODS[arm][0]} ({budgets[arm]})" for arm in arms])
        ax.grid(axis="x", color="#DFE3E9", lw=.55)
        ax.tick_params(axis="y", length=0, labelsize=8.1)
        ax.axvline(ref / 1000, ls="--", color=METHODS[RA][1], lw=.85, alpha=.75)
        for j, arm in enumerate(arms):
            value = best[arm][i]
            _, color, _, marker = METHODS[arm]
            ax.hlines(j, ref / 1000, value / 1000, color="#ADB4C2", lw=1)
            ax.plot(value / 1000, j, marker=marker, ms=5.7, color=color, zorder=4)
            rows.append((seed, arm, METHODS[arm][0], budgets[arm], value, ref, value - ref))
    fig.supxlabel("Best feasible energy (kWh)", fontsize=10)
    write_csv(output, name, ["seed", "arm", "method", "evaluation", "best_feasible_Wh",
                             "ra128_best_feasible_Wh", "delta_vs_ra128_Wh"], rows)
    save(fig, output, name)


def attainment(output, steps, incumbent):
    name = "03_target_attainment"
    fig, ax = plt.subplots(figsize=(6.9, 3.25), layout="constrained")
    budget_axis(ax)
    ax.set(ylim=(3.65, 6.28), yticks=[4, 5, 6], ylabel="Seeds attaining 47,500 Wh (out of 6)")
    rows = []
    for i, (arm, values) in enumerate(incumbent.items()):
        reached = values <= TARGET_WH
        counts = reached.sum(axis=0)
        style = line_style(arm)
        # Interleave markers in time so exactly coincident step paths remain identifiable.
        markers = [15 + 9 * i + 55 * j for j in range(5)]
        ax.step(steps, counts, where="post", markevery=markers, **style)
        for col, step in enumerate(steps):
            rows.append((step, arm, METHODS[arm][0], TARGET_WH, counts[col], len(SEEDS),
                         *(int(hit) for hit in reached[:, col])))
    ax.scatter([32], [4], color="#232832", s=19, zorder=7, clip_on=False)
    ax.annotate("4/6 at evaluation 32\n(shared initialization)", xy=(32, 4),
                xytext=(51, 4.35), fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": "#5D6574", "lw": .8})
    ax.legend(loc="lower right", ncols=2, columnspacing=1, fontsize=8.3)
    write_csv(output, name, ["evaluation", "arm", "method", "target_Wh", "attained_seeds",
                             "total_seeds", *(f"seed_{seed}_attained" for seed in SEEDS)], rows)
    save(fig, output, name)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=here.parents[1] / "results" / ARCHIVE)
    parser.add_argument("--output", type=Path, default=here)
    parser.add_argument("--font-dir", type=Path, help="Optional TeX Gyre Heros TTF directory")
    args = parser.parse_args()
    settlements = read_settlements(args.source)
    incumbent = rebuild_and_verify(args.source, settlements)
    args.output.mkdir(parents=True, exist_ok=True)
    configure_style(args.font_dir)
    steps = np.arange(INITIAL, BUDGET + 1)
    convergence(args.output, steps, incumbent)
    paired_budgets(args.output, incumbent)
    attainment(args.output, steps, incumbent)
    print(f"Verified {len(settlements):,} ledger settlements and "
          f"{len(SEEDS) * len(METHODS) * len(CHECKPOINTS)} paired checkpoint rows.")
    for arm, values in incumbent.items():
        hits = (values <= TARGET_WH).sum(axis=0)
        print(f"{METHODS[arm][0]}: 320 mean {values[:, -1].mean():.2f} Wh; "
              f"attainment at checkpoints {[int(hits[step - INITIAL]) for step in CHECKPOINTS]}")


if __name__ == "__main__":
    main()
