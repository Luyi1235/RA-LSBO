"""Compare risk predictions on candidates visited by the archived full RA policy."""

import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.x57_formal320_ablation import preflight
from experiments.x57_five_method_paper import run as formal
from ra_lsbo.risk_core.observations import finite
from ra_lsbo.x57_cold_feedback import risk_observation
from ra_lsbo.x57_cold_risk import CompletionPosterior
from ra_lsbo.x57_formal_native import FormalNative

import numpy as np
import torch


def energy_truth(feedback):
    value = feedback["constraints"].get("usable_energy")
    if finite(value) and feedback["constraint_kinds"].get("usable_energy") == "exact":
        return int(value <= 0)
    if "usable_energy" in feedback.get("known_constraint_violations", ()):
        return 0
    return None


def predict_seed(problem, seed, history, directory, through, forecast):
    full = FormalNative(problem, formal.RA, seed, history[:32], directory / "full")
    exact = FormalNative(problem, "no_partial_energy", seed, history[:32], directory / "exact")
    energy_fits = []

    def capture(rep, bounds):
        model = full_fit(rep, bounds)
        energy_fits.append((model, rep, bounds))
        return model

    full_fit = full._fit_energy
    full._fit_energy = capture
    for step in range(33, through + 1):
        row = history[step - 1]
        candidate = problem.candidate_class(**row["candidate"])
        energy_fits.clear()
        full.optimizer.settings.use_prior = False
        proposal, phase, _ = full.ask()
        preflight.require((problem.space.key(proposal), phase) == (row["candidate_id"], row["phase"]),
                          f"Frozen RA proposal mismatch at {seed}/{step}")
        preflight.require(len(energy_fits) == 1, f"Expected one fitted energy model at {seed}/{step}")
        energy, rep, bounds = energy_fits[0]
        # The comparison uses the full policy's fitted representation and
        # bounds at this decision. The exact-only energy fit sees the same prefix.
        exact.history = full.history
        exact.optimizer.observations = full.optimizer.observations
        exact_energy = exact._fit_energy(rep, bounds)
        evidence = [(obs.candidate, label) for obs, saved in zip(full.optimizer.observations, full.history)
                    if (label := risk_observation(saved, False)) is not None]
        candidates, labels = zip(*evidence)
        pooled = CompletionPosterior(rep, candidates, labels, seed)
        isolated = CompletionPosterior(rep, candidates, labels, seed, branch_isolated=True)
        branch = problem.space.branch_key(candidate.discrete)
        features = rep.features([candidate])
        probabilities = dict(
            seed=seed, evaluation=step, candidate_id=row["candidate_id"],
            branch=str(branch),
            branch_history_n=sum(problem.space.branch_key(obs.candidate.discrete) == branch
                                 for obs in full.optimizer.observations),
            branch_completion_n=sum(problem.space.branch_key(point.discrete) == branch
                                    for point in candidates),
            energy_full=float(energy.log_probability(features).exp().item()),
            energy_exact_only=float(exact_energy.log_probability(features).exp().item()),
            completion_full=float(pooled.probabilities([candidate])[0]),
            completion_branch_only=float(isolated.probabilities([candidate])[0]),
        )
        forecast.write(probabilities)
        result = row["feedback"]
        completion = result["completion"]
        yield dict(probabilities, energy_truth=energy_truth(result),
                   completion_truth=None if completion is None else int(completion))
        full.tell(row)


class Forecast:
    def __init__(self, output):
        self.output = output
        self.writer = None

    def write(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.output, fieldnames=list(row), lineterminator="\n")
            self.writer.writeheader()
        self.writer.writerow(row)
        self.output.flush()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    results = []
    dimensions = (("energy", "energy_full", "energy_exact_only"),
                  ("completion", "completion_full", "completion_branch_only"))
    for seed in formal.SEEDS:
        for outcome, full, variant in dimensions:
            truth = f"{outcome}_truth"
            known = [row for row in rows if row["seed"] == seed and row[truth] is not None]
            results.append(dict(seed=seed, outcome=outcome, n=len(known),
                                brier_full=np.mean([(r[full] - r[truth]) ** 2 for r in known])
                                if known else None,
                                brier_variant=np.mean([(r[variant] - r[truth]) ** 2 for r in known])
                                if known else None))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=formal.WORKSPACE)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=range(33, 129), default=128)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    archive = args.archive or (args.workspace / "archives/ra-lsbo-paper-main" /
                               f"{preflight.RUN_NAME}-fca0e574.zip")
    plan, trajectories = preflight.load_archive(archive)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(prefix="x57-ablation-forecast-") as scratch, (
        args.output / "predictions_before_feedback.csv"
    ).open("w", encoding="utf-8", newline="") as stream:
        root = Path(scratch)
        problem, _, _, _ = formal.prepare(root, args, formal.launcher_module())
        preflight.require(problem.contract_id == plan["contract_id"], "Physical contract mismatch")
        forecast = Forecast(stream)
        for seed, history in trajectories.items():
            directory = root / str(seed)
            directory.mkdir()
            rows.extend(predict_seed(problem, seed, history, directory, args.through, forecast))
            print(f"{seed}: scored through {args.through}", flush=True)
    write_csv(args.output / "predictions.csv", rows)
    write_csv(args.output / "brier_by_seed.csv", summarize(rows))


if __name__ == "__main__":
    main()
