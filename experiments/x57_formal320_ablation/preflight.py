"""Offline verification for the X-57 Formal320 risk ablations."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.x57_five_method_paper import run as formal
from experiments.x57_five_method_paper.durable import write
from ra_lsbo.x57_cold_feedback import normalize
from ra_lsbo.x57_cold_risk import _kernel
from ra_lsbo.x57_energy_surrogate import EnergyAcquisition, feature_bounds
from ra_lsbo.x57_formal_native import FormalNative

import numpy as np
import torch

BASE = "68b85343fc4ace000393b790fddf5a50bde3b963"
SOURCE = "fca0e5748b498bf40863374bd5318846ae784a13"
RUN_NAME = "x57-formal320-fresh-20261130-140519"
ZIP_SHA256 = "518395fcd309bc342cd2f2044ba4564be4a0b3a8cabdc8d5bc770962fb90e800"
ENDS = {"no_partial_energy": 128, "no_cross_branch_completion": 128, "no_risk_head": 320}
NEW_CALLS = len(formal.SEEDS) * sum(end - formal.INITIAL for end in ENDS.values())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_archive(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    require(checksum.hexdigest() == ZIP_SHA256, f"Archive checksum mismatch: {path}")
    prefix = f"results/{RUN_NAME}"
    trajectories = {}
    with ZipFile(path) as archive:
        plan = json.loads(archive.read(f"{prefix}/run_plan.json"))
        require((plan["code_sha"], plan["initial_count"], plan["total_budget_per_arm"],
                 plan["distance_nmi"], plan["target_Wh"], plan["terminal_energy_cap_Wh"],
                 plan["mean_switch_evaluation"], tuple(plan["seeds"])) ==
                (BASE, 32, 320, 47.5, 47500, 47000, 33, formal.SEEDS),
                "Unexpected archive plan")
        for seed in formal.SEEDS:
            rows = {}
            with archive.open(f"{prefix}/calls_{seed}.jsonl.gz") as blob:
                with gzip.GzipFile(fileobj=blob) as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row["event"] != "settled" or row["arm"] not in ("shared", formal.RA):
                            continue
                        step = row["evaluation"]
                        arm = "shared" if step <= formal.INITIAL else formal.RA
                        require(row["seed"] == seed and row["arm"] == arm and row["charged"] is True
                                and step not in rows, f"Invalid archive slot {seed}/{step}")
                        rows[step] = row
            require(set(rows) == set(range(1, 321)), f"Incomplete RA trajectory for {seed}")
            trajectories[seed] = [rows[i] for i in range(1, 321)]
    return plan, trajectories


def verify_fixtures(problem, plan, seed, initial):
    for saved, roster in zip(initial, plan["rosters"][str(seed)]["records"]):
        candidate = problem.candidate_class(**saved["candidate"])
        checks = problem.problem.precheck(candidate)
        require((roster["position"], roster["candidate_id"], roster["candidate"], roster["precheck"]) ==
                (saved["evaluation"], saved["candidate_id"], saved["candidate"], saved["precheck"])
                and problem.space.key(candidate) == saved["candidate_id"]
                and checks == saved["precheck"]
                and normalize(saved["worker_result"], problem.required_constraints, checks, "rcaide")
                == saved["feedback"], f"Archived initialization mismatch for {seed}/{saved['evaluation']}")


def inspect_seed(problem, plan, seed, history, root):
    initial, next_row = history[:32], history[32]
    verify_fixtures(problem, plan, seed, initial)
    adapters = {}
    results = {}
    for arm in (formal.RA, *ENDS):
        adapter = FormalNative(problem, arm, seed, initial, root / f"{seed}-{arm}")
        adapter.optimizer.settings.use_prior = False
        if arm == "no_risk_head":
            original_score = EnergyAcquisition.score
            ranking_calls = []

            def verify_score(acquisition, features):
                raw = acquisition.native
                require(raw.domain_model is None and raw.success_model is None and raw.success_rate == 1,
                        "Native solver weighting leaked into the ablation")
                require("usable_energy" not in raw.required_constraints,
                        "Duplicate energy constraint in acquisition")
                with torch.no_grad():
                    expected = acquisition.log_acquisition(features.unsqueeze(-2)).numpy()
                actual = original_score(acquisition, features)
                np.testing.assert_array_equal(actual, expected)
                ranking_calls.append(len(features))
                return actual

            with patch.object(EnergyAcquisition, "score", verify_score):
                point, phase, diagnostics = adapter.ask()
            require(len(ranking_calls) >= 2, "Expected raw-pool and final ranking")
        else:
            point, phase, diagnostics = adapter.ask()
        key = problem.space.key(point)
        if arm == formal.RA:
            require((key, phase) == (next_row["candidate_id"], next_row["phase"]),
                    f"Frozen RA proposal mismatch for {seed}: {key} != {next_row['candidate_id']}")
        adapters[arm] = adapter
        results[arm] = dict(candidate_id=key, phase=phase, risk_mode=diagnostics.get("risk_mode"),
                            energy_fit=diagnostics.get("engineering_energy_fit"))
    full = adapters[formal.RA]
    rep = full.optimizer.representation
    # Use the exact same representation, fit bounds, and candidate set.
    bounds = feature_bounds(rep)
    candidates = [problem.candidate_class(**row["candidate"]) for row in initial + [next_row]]
    features = rep.features(candidates)
    partial = full._fit_energy(rep, bounds)
    exact = adapters["no_partial_energy"]._fit_energy(rep, bounds)
    risk_off = adapters["no_risk_head"]._fit_energy(rep, bounds)
    require(len(exact.exact) == len(risk_off.exact) == len(partial.exact)
            and len(exact.exact) > 0 and len(exact.intervals) == len(risk_off.intervals) == 0,
            f"Unexpected exact-only evidence for {seed}")
    torch.testing.assert_close(exact.log_probability(features), risk_off.log_probability(features),
                               rtol=0, atol=0)
    require(results["no_risk_head"]["risk_mode"] == "engineering_only_native_search",
            f"Engineering-only search path was not used for {seed}")
    return dict(arms=results, full_partial_count=len(partial.intervals),
                exact_count=len(exact.exact), exact_model_partial_count=len(exact.intervals))


def verify_kernel():
    features = torch.tensor([[.2, 0., 1., 0.], [.6, 0., 1., 0.], [.8, 0., 1., 1.]],
                            dtype=torch.double, requires_grad=True)
    scale = torch.ones(1, dtype=torch.double)
    full = _kernel(features, features, scale)
    isolated = _kernel(features, features, scale, branch_isolated=True)
    same = features[:, -1, None] == features[:, -1]
    torch.testing.assert_close(isolated[same], full[same], atol=0, rtol=0)
    torch.testing.assert_close(isolated[~same], torch.zeros_like(isolated[~same]), atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(isolated[0, 2], features)[0],
                               torch.zeros_like(features), atol=0, rtol=0)



def verify_resume(problem, source, root):
    from experiments.x57_five_method_paper.durable import write
    from experiments.x57_formal320_ablation.run import Campaign

    output = root / "resume-check"
    output.mkdir()
    plan = {"workers": 2, "confirmation_exclusions": []}
    seed, arm, step = source["seed"], "no_partial_energy", 33
    task = f"{seed}/{arm}/{step:03d}"
    folder = output / "tasks" / task
    folder.mkdir(parents=True)
    started = dict(source, arm=arm, task_id=task, event="worker_started")
    write(folder / "started.json", started)
    proposal = {key: source[key] for key in ("candidate", "phase", "proposal")}
    with patch("subprocess.Popen", side_effect=AssertionError("Unexpected physical launch")):
        interrupted = Campaign(output, plan, problem, {})
        try:
            interrupted.evaluate(seed, arm, step, proposal)
        except RuntimeError as exc:
            require("no verified response" in str(exc), str(exc))
        else:
            raise ValueError("Started call without response must be preserved")
        write(folder / "response.json", source["worker_result"])
        interrupted.recover()
        restarted = Campaign(output, plan, problem, {})
        restarted.recover()
        row = restarted.evaluate(seed, arm, step, proposal)
        require(row["feedback"] == source["feedback"] and len(restarted.rows) == 1,
                "Recovered settlement changed or was counted twice")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=formal.WORKSPACE)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    archive = args.archive or (args.workspace / "archives/ra-lsbo-paper-main" /
                               f"{RUN_NAME}-fca0e574.zip")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    launcher = formal.launcher_module()
    os.environ["PATH"] = str(Path(launcher.git_exe()).parent) + os.pathsep + os.environ["PATH"]
    plan, trajectories = load_archive(archive)
    verify_kernel()
    require(NEW_CALLS == 2880, "Incorrect physical budget")
    with TemporaryDirectory(prefix="x57-ablation-preflight-") as directory:
        root = Path(directory)
        problem, _, environment, overlay = formal.prepare(root, args, launcher)
        require(problem.contract_id == plan["contract_id"] and formal.digest(environment) == formal.digest(plan["environment"])
                and overlay == plan["worker_overlay_sha256"], "Frozen physical identity mismatch")
        verify_resume(problem, trajectories[formal.SEEDS[0]][32], root)
        results = {}
        for seed, history in trajectories.items():
            results[str(seed)] = inspect_seed(problem, plan, seed, history, root)
            print(f"{seed}: archived RA proposal and ablation evidence verified", flush=True)
    report = dict(source_sha=SOURCE, base_code_sha=BASE, planned_new_rcaide_calls=NEW_CALLS,
                  actual_new_rcaide_calls=0, shared_rows=192, optimizer_budget=320, ends=ENDS,
                  branch_kernel_verified=True, durable_resume_verified=True, seeds=results)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write(args.report, report)
    print("Preflight complete: 6 seeds, 192 shared observations, 0 new RCAIDE calls.", flush=True)


if __name__ == "__main__":
    main()
