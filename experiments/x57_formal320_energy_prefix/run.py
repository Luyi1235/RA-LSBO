"""Replay full RA through evaluation 64; use exact energy from evaluation 65."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
import csv
import ctypes
from io import TextIOWrapper
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.x57_five_method_paper import run as formal
from experiments.x57_five_method_paper.durable import execute, locked, read, write
from experiments.x57_formal320_ablation import preflight as pre
from experiments.x57_formal320_ablation.run import Campaign
from ra_lsbo.x57_formal_native import FormalNative, TORCH_LOCK
from ra_lsbo.x57_energy_surrogate import EnergyPosterior, energy_training_row
from ra_lsbo.x57_energy_stop import prefix_energy
import torch

ARM = "partial_energy_until_64"
CONTROL = "no_partial_energy"
BASE = "18c30eb18532c58b31f7aa5ac632fda5d4c23adc"
CONTROL_SHA = "02f9f6c81c03b3cf75902ca90964c309dbfef1df"
CONTROL_DIR = "results/x57-formal320-risk-ablation-20261204-200744-two-arms-128"
DEFAULT_OUTPUT = formal.WORKSPACE / "runs/x57-formal320-energy-prefix-64-to-128"
STEPS = (64, 96, 128)
TOTAL = 384


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        if not kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000):
            raise OSError("Could not lower Windows process priority")


class ForkNative(FormalNative):
    switch_enabled = True

    def _fit_energy(self, representation, bounds):
        if not self.switch_enabled or len(self.history) < 64:
            model = super()._fit_energy(representation, bounds)
        else:
            evidence = [energy_training_row(r, f"{r['evaluation']}:{r['candidate_id']}",
                                            self.distance, prefix_energy, True, exact_only=True)[0]
                        for r in self.history]
            model = EnergyPosterior(representation, [o.candidate for o in self.optimizer.observations],
                                    evidence, self.seed, bounds)
            pre.require(len(model.intervals) == 0, "Partial energy in the exact-only fit")
        self.energy_model = model
        return model


def best(rows):
    return min(r["feedback"]["objective_Wh"] for r in rows if r["feedback"]["usable"])


def propose(adapter):
    adapter.energy_model = None
    adapter.optimizer.settings.use_prior = False
    return adapter.ask()


def validate(point, phase, problem, row):
    pre.require((problem.space.key(point), phase) == (row["candidate_id"], row["phase"]),
                f"Proposal identity mismatch at {row['seed']}/{row['evaluation']}")


def replay(problem, plan, seed, history, scratch, fork):
    pre.verify_fixtures(problem, plan, seed, history[:32])
    adapter = ForkNative(problem, formal.RA, seed, history[:32], scratch)
    adapter.switch_enabled = fork
    ids = [r["candidate_id"] for r in adapter.history]
    for row in history[32:64]:
        point, phase, _ = propose(adapter)
        validate(point, phase, problem, row)
        ids.append(problem.space.key(point))
        adapter.tell(row)
    return adapter, ids


def checkpoint_64(archive):
    with ZipFile(archive) as z, TextIOWrapper(
        z.open(f"results/{pre.RUN_NAME}/paired_64.csv"), encoding="utf-8"
    ) as f:
        return {int(r["seed"]): float(r["best_Wh"]) for r in csv.DictReader(f)
                if r["arm"] == formal.RA}


def describe(adapter, point, phase, info):
    model = adapter.energy_model
    pre.require(model is not None and info.get("risk_mode") == "risk_weighted_native_search"
                and not info.get("engineering_fallback") and "score" in info
                and math.isfinite(info["score"]), "Expected fitted energy and completion in native ranking")
    with torch.no_grad():
        features = adapter.optimizer.representation.features([point])
        p_energy = float(model.log_probability(features).exp().item())
    return dict(candidate_id=adapter.problem.space.key(point), candidate=point.to_dict(),
                phase=phase, score=info["score"], p_complete=info.get("p_complete"),
                p_usable_energy=p_energy, energy_exact=len(model.exact),
                energy_partial=len(model.intervals), risk_mode=info["risk_mode"])


def verification_job(workspace, output, seed, history, plan, expected):
    configure()
    with TemporaryDirectory(prefix=f"verify-{seed}-", dir=output) as scratch, (
        output / f"replay_{seed}.log"
    ).open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log):
        d = Path(scratch)
        problem = setup(d, workspace, plan)
        result = {}
        ids_full = None
        for fork in (False, True):
            model, ids = replay(problem, plan, seed, history, d / ("fork" if fork else "full"), fork)
            pre.require(len(ids) == 64 and best(model.history) == expected, f"Invalid prefix for {seed}")
            point, phase, info = propose(model)
            if not fork:
                validate(point, phase, problem, history[64])
                ids_full = ids
            else:
                pre.require(ids == ids_full, "Different prefix before intervention")
            result["fork" if fork else "full"] = describe(model, point, phase, info)
            if not fork:
                result["full"]["archived_score"] = history[64]["proposal"]["score"]
        pre.require(result["fork"]["energy_partial"] == 0, "Unverified intervention")
        return dict(seed=seed, best_64_Wh=expected, candidate_hashes_1_to_64=ids_full, **result)


def setup(output, workspace, archived):
    launcher = formal.launcher_module()
    problem, prereg, env, overlay = formal.prepare(output, SimpleNamespace(workspace=workspace), launcher)
    pre.require(problem.contract_id == archived["contract_id"]
                and formal.digest(env) == formal.digest(archived["environment"])
                and overlay == archived["worker_overlay_sha256"], "Frozen physical identity mismatch")
    problem._energy_prefix_prereg = prereg
    return problem


class ForkCampaign(Campaign):
    def event(self, row):
        # Reuse durable event handling and logging, substituting the fork budget.
        with self.mutex:
            key = row["task_id"], row["event"]
            if key in self.seen_events:
                return
            with self.ledger.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self.seen_events.add(key)
            if row["event"] == "settled":
                self.rows[row["task_id"]] = row
            msg = (f"{row['seed']} {ARM} {row['evaluation']} {row['event']} "
                   f"settled={len(self.rows)}/{TOTAL} workers={self.active}/{self.plan['workers']} "
                   f"utc={formal.utc_now()}")
            with (self.output / "progress.log").open("a", encoding="utf-8") as stream:
                stream.write(msg + "\n")
            print(msg, flush=True)

    def advance(self, seed, history, archived, verified):
        with TemporaryDirectory(prefix=f"online-{seed}-", dir=self.output) as scratch:
            with TORCH_LOCK, self.slot():
                model, ids = replay(self.problem, archived, seed, history, Path(scratch) / "optimizer", True)
                pre.require(ids == verified["candidate_hashes_1_to_64"]
                            and best(model.history) == verified["best_64_Wh"], "Replayed prefix changed")
            for step in range(65, 129):
                with TORCH_LOCK, self.slot():
                    point, phase, proposal = propose(model)
                    if step == 65:
                        pre.require(describe(model, point, phase, proposal) == verified["fork"],
                                    f"Fork proposal changed after validation: {seed}")
                    pre.require(model.energy_model is not None
                                and proposal.get("risk_mode") == "risk_weighted_native_search"
                                and not proposal.get("engineering_fallback")
                                and len(model.energy_model.intervals) == 0,
                                f"Energy intervention or completion search failed: {seed}/{step}")
                    proposal.update(energy_feedback_mode="exact_only", performance_gp_use_learned_mean=False)
                row = self.evaluate(seed, ARM, step, dict(candidate=point.to_dict(), phase=phase, proposal=proposal))
                with TORCH_LOCK, self.slot():
                    # FormalNative checks the policy identity; the durable ledger retains the fork arm.
                    model.tell(dict(row, arm=formal.RA))

def controls(launcher):
    return {step: {int(r["seed"]): float(r["variant_best_Wh"]) for r in csv.DictReader(
        launcher.git(ROOT, "show", f"{CONTROL_SHA}:{CONTROL_DIR}/paired_{step}.csv")
        .decode().splitlines()) if r["arm"] == CONTROL} for step in (64, 128)}


def summarize(output, archive, histories, campaign, launcher):
    # The completed ablation ledger is read directly from its immutable Git objects.
    import gzip
    tables = {}
    for seed, history in histories.items():
        raw = launcher.git(ROOT, "show", f"{CONTROL_SHA}:{CONTROL_DIR}/calls_{seed}.jsonl.gz")
        exact = {}
        for line in gzip.decompress(raw).splitlines():
            row = json.loads(line)
            if row["arm"] == CONTROL and row["event"] == "settled":
                step = row["evaluation"]
                pre.require(step not in exact and row["seed"] == seed and row["charged"]
                            and row["feedback"]["outcome"] != "infrastructure_error", "Invalid control settlement")
                exact[step] = row
        pre.require(set(exact) == set(range(33, 129)), "Incomplete exact-only control")
        fork = history[:64] + [campaign.rows[f"{seed}/{ARM}/{i:03d}"] for i in range(65,129)]
        exact_history = history[:32] + [exact[i] for i in range(33,129)]
        tables[seed] = {formal.RA: history[:128], CONTROL: exact_history, ARM: fork}
    known = controls(launcher)
    source64 = checkpoint_64(archive)
    for step in STEPS:
        rows = []
        for seed, arms in tables.items():
            common = source64[seed]
            for arm, h in arms.items():
                actual = best(h[:step])
                own64 = best(h[:64])
                if arm == CONTROL and step in known:
                    pre.require(actual == known[step][seed], "Archived exact-only baseline mismatch")
                if arm in (formal.RA, ARM):
                    pre.require(own64 == common, "Shared prefix mismatch")
                rows.append(dict(seed=seed, arm=arm, evaluation=step, common_full_ra_64_Wh=common,
                                 own_64_Wh=own64, best_Wh=actual,
                                 reduction_from_common_64_Wh=common - actual,
                                 improvement_after_own_64_Wh=own64 - actual))
        path = output / f"paired_{step}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    if sys.argv[1:2] == ["--physical-worker"]:
        configure()
        execute(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workspace", type=Path, default=formal.WORKSPACE)
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.publish and not args.physical:
        parser.error("--publish requires --physical")
    configure()
    launcher = formal.launcher_module()
    git = launcher.git
    code = git(ROOT, "rev-parse", "HEAD").decode().strip()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    workspace = args.workspace.resolve()
    archive = workspace / "archives/ra-lsbo-paper-main" / f"{pre.RUN_NAME}-fca0e574.zip"
    formal.ENTRY = Path(__file__).resolve()
    with locked(workspace / ".x57-formal320-energy-prefix.lock"):
        archived, histories = pre.load_archive(archive)
        audit_file = output / "verification.json"
        if not args.physical:
            write(output / "verification_status.json", dict(status="replaying", passed=0, total=6))
            expected = checkpoint_64(archive)
            results = {}
            with ProcessPoolExecutor(max_workers=6) as pool:
                futures = {pool.submit(verification_job, workspace, output, seed, h[:65],
                                       archived, expected[seed]): seed for seed, h in histories.items()}
                for f in as_completed(futures):
                    seed = futures[f]
                    results[str(seed)] = f.result()
                    write(output / "verification_status.json", dict(status="replaying", passed=len(results), total=6))
                    print(f"Seed {seed}: replay 1-64 and frozen proposal 65 verified", flush=True)
            write(audit_file, dict(base_code_sha=BASE, source_sha=pre.SOURCE, validation_code_sha=code,
                                   new_rcaide_calls=0, seeds=results))
            write(output / "verification_status.json", dict(status="passed", passed=6, total=6))
            return
        pre.require(not git(ROOT, "status", "--porcelain", "--untracked-files=no"), "Physical run requires clean code")
        preflight = read(audit_file)
        pre.require(preflight["source_sha"] == pre.SOURCE and preflight["base_code_sha"] == BASE
                    and preflight["validation_code_sha"] == code and len(preflight["seeds"]) == 6,
                    "Missing replay of the exact code SHA")
        ref = "refs/heads/dev/x57-formal320-energy-prefix"
        pre.require(git(ROOT, "ls-remote", "--exit-code", "origin", ref).decode().split()[0] == code,
                    "Frozen code is not on GitHub")
        problem = setup(output, workspace, archived)
        prereg = problem._energy_prefix_prereg
        plan = dict(schema="x57_formal320_energy_prefix_v1", code_sha=code, source_sha=pre.SOURCE,
                    control_result_sha=CONTROL_SHA, workers=6, seeds=list(formal.SEEDS), expected_calls=TOTAL,
                    parent_batch="x57-formal320-risk-ablation-20261204-200744", optimizer_budget=320,
                    distance_nmi=47.5, terminal_energy_cap_Wh=47000, target_Wh=47500,
                    contract_id=problem.contract_id, switch_at=65, end=128, arm=ARM,
                    confirmation_exclusions=formal.exclusions(prereg))
        plan_file = output / "run_plan.json"
        if plan_file.exists():
            pre.require(read(plan_file) == plan, "Resume plan mismatch")
        else:
            write(plan_file, plan)
        campaign = ForkCampaign(output, plan, problem, dict(os.environ))
        campaign.recover()
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(campaign.advance, seed, h, archived, preflight["seeds"][str(seed)]): seed
                       for seed, h in histories.items()}
            for f in as_completed(futures):
                try:
                    f.result()
                except Exception as e:
                    campaign.errors[str(futures[f])] = repr(e)
                    write(output / "errors.json", campaign.errors)
                    print(f"Seed {futures[f]} stopped: {e}", flush=True)
        complete = not campaign.errors and len(campaign.rows) == TOTAL
        if complete:
            summarize(output, archive, histories, campaign, launcher)
        write(output / "report.json", dict(status="complete" if complete else "incomplete",
                                           settled_total=len(campaign.rows), errors=campaign.errors,
                                           peak_compute_workers=campaign.peak))
        if not complete:
            raise SystemExit(1)
        if args.publish:
            from experiments.x57_five_method_paper.publish import publish
            sha = publish(output, expected_calls=TOTAL, extra_patterns=(
                "verification.json", "verification_status.json", "replay_*.log", "progress.log"))
            write(output / "publication.json", dict(status="published", result_sha=sha))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(repr(exc), file=sys.stderr, flush=True)
        raise
