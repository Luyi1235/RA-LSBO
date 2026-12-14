"""Run the X-57 shared-stage energy development pilot with two live arms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime, timedelta, timezone
import gzip
import json
import os
from pathlib import Path
import signal
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.x57_cold_nested_four import run as nested
from experiments.x57_five_method_paper import run as official
from experiments.x57_five_method_paper.durable import execute, locked, read, write
from ra_lsbo.budget import digest
from ra_lsbo.x57_cold_worker import sha256, utc_now
from ra_lsbo.x57_energy_stop import verified_stop

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA = "ce3b3cfc380b7c925dc8108a36e79c59783f4b2e"
ARCHIVE_PATH = "results/x57-cold-nested-four-fresh-20261211-210347"
FORMAL = "runs/x57-formal320-fresh-20261130-140519"
SEEDS = nested.SEEDS
ARMS = ("response_full", "response_masked")
BASELINE = "original_n8_interval"
CHECKPOINTS = 8, 16, 24, 32, 48, 64
TARGET, END, BUDGET = 47500, 64, 320
TOTAL = len(SEEDS) * len(ARMS) * (END-8)


def archive_rows(launcher, seed, *, baseline=False):
    blob = launcher.git(ROOT, "show", f"{ARCHIVE_SHA}:{ARCHIVE_PATH}/calls_{seed}.jsonl.gz")
    shared, online = {}, {}
    for line in gzip.decompress(blob).splitlines():
        row = json.loads(line)
        if row["event"] != "settled" or row["seed"] != seed or row["charged"] is not True:
            continue
        arm, position = row["arm"], row["evaluation"]
        if arm == "shared" and position <= 8:
            shared[position] = row
        elif baseline and arm == "n8_interval":
            online[position] = row
    if sorted(shared) != list(range(1, 9)) or (baseline and sorted(online) != list(range(9, 65))):
        raise ValueError(f"Missing archived rows for {seed}")
    return [shared[i] for i in range(1, 9)] + [online[i] for i in sorted(online)]


def summarize(seed, arm, history):
    feasible = [row for row in history if row["feedback"]["usable"]]
    targets = [row["evaluation"] for row in feasible if row["feedback"]["objective_Wh"] <= TARGET]
    violations = Counter()
    fitted = []
    fallbacks = Counter()
    for row in history:
        feedback, proposal = row["feedback"], row["proposal"]
        bad = set(feedback.get("known_constraint_violations", ()))
        bad.update(k for k, v in feedback["constraints"].items() if v is not None and v > 0.)
        if verified_stop(row["worker_result"]):
            bad.add("usable_energy")
        violations.update(bad)
        audit = proposal.get("engineering_energy_fit", {})
        if audit.get("mode") == "common_stage_response":
            fitted.append((row["evaluation"], audit["partial_cruise"], audit["remaining"]["n_interval"]))
        for field in ("response_energy_fallback", "engineering_fallback", "risk_fallback", "completion_fallback",
                      "prediction_audit_error"):
            if proposal.get(field):
                fallbacks[field] += 1
    return dict(seed=seed, arm=arm, available=len(history), shared8_feasible=sum(r["feedback"]["usable"] for r in history[:8]),
                first_feasible=feasible[0]["evaluation"] if feasible else None,
                first_target=targets[0] if targets else None,
                target_in_initialization=bool(targets and targets[0] <= 8),
                best_Wh=min((r["feedback"]["objective_Wh"] for r in feasible), default=None),
                usable_designs=len(feasible), no_feasible=not feasible,
                constraint_violations=dict(violations), fallback_counts=dict(fallbacks),
                max_partial_cruise=max((r[1] for r in fitted), default=0),
                max_remaining_bounds=max((r[2] for r in fitted), default=0),
                first_partial_cruise_fit=next((r[0] for r in fitted if r[1]), None),
                first_remaining_bound_fit=next((r[0] for r in fitted if r[2]), None))


class Campaign(official.Campaign):
    arms = ARMS
    worker_entry = HERE / "run.py"
    initial_by_arm = dict.fromkeys(ARMS, 8)
    expected_total = TOTAL

    def __init__(self, output, plan, problem, env, initial, launcher):
        super().__init__(output, plan, problem, env)
        self.initial = initial
        self.launcher = launcher
        self.baseline = None
        self.started = {task for task, event in self.seen_events if event == "worker_started"}
        self.best = {arm: min((row["feedback"]["objective_Wh"] for rows in initial.values()
                              for row in rows if row["feedback"]["usable"]), default=None) for arm in self.arms}
        for row in self.rows.values():
            self.update_best(row)
        self.reused_settlements = len(self.rows)
        self.progress("running")

    def update_best(self, row):
        if row["feedback"]["usable"]:
            arm, value = row["arm"], row["feedback"]["objective_Wh"]
            if self.best[arm] is None or value < self.best[arm]:
                self.best[arm] = value

    def progress(self, status, recent=None):
        elapsed = monotonic()-self.clock
        completed_now = len(self.rows)-self.reused_settlements
        eta = (self.expected_total-len(self.rows))*elapsed/completed_now if completed_now > 0 else None
        failed = sum(row["feedback"]["outcome"] in ("infrastructure_error", "numerical_nonconvergence")
                     for row in self.rows.values())
        write(self.output / "progress.json", dict(status=status, settled=len(self.rows), started=len(self.started),
              planned=self.expected_total, active_slots=self.active, workers=self.plan["workers"], peak_slots=self.peak,
              elapsed_seconds=round(elapsed), eta_seconds=round(eta) if eta is not None else None,
              best_Wh=self.best, failed=failed, errors=self.errors, recent=recent, updated_at_utc=utc_now()))

    def event(self, row):
        super().event(row)
        with self.mutex:
            if row["event"] == "worker_started":
                self.started.add(row["task_id"])
            elif row["event"] == "settled":
                self.update_best(row)
            self.progress("running", {k: row[k] for k in ("seed", "arm", "evaluation", "event")})

    def checkpoints(self):
        for end in CHECKPOINTS:
            if end not in self.exported and len(self.rows) >= len(SEEDS)*len(self.arms)*(end-8) and self.export(end):
                self.exported.add(end)

    def export(self, end):
        histories = {(seed, arm): self.initial[seed] + self.history(seed, arm, 9, end) for seed in SEEDS for arm in self.arms}
        if any(len(history) != end for history in histories.values()):
            return False
        if end > 8 and self.baseline is None:
            # Reporting only. No baseline row is passed to either optimizer.
            self.baseline = {seed: archive_rows(self.launcher, seed, baseline=True) for seed in SEEDS}
        for seed in SEEDS:
            histories[seed, BASELINE] = self.initial[seed] if end == 8 else self.baseline[seed][:end]
        table = [summarize(seed, arm, history) for (seed, arm), history in histories.items()]
        pairs = []
        endpoints = {(row["seed"], row["arm"]): row for row in table}
        for left, right in ((ARMS[0], BASELINE), (ARMS[1], BASELINE), ARMS):
            for seed in SEEDS:
                a, b = endpoints[seed, left]["best_Wh"], endpoints[seed, right]["best_Wh"]
                la, lb = (a is None, a or 0.), (b is None, b or 0.)
                pairs.append(dict(seed=seed, left=left, right=right,
                                  shared8_feasible=endpoints[seed, left]["shared8_feasible"],
                                  left_best_Wh=a, right_best_Wh=b, improvement_Wh=b-a if a is not None and b is not None else None,
                                  result="win" if la < lb else "loss" if la > lb else "tie"))
        aggregate = []
        for left, right in dict.fromkeys((r["left"], r["right"]) for r in pairs):
            rs = [r for r in pairs if (r["left"], r["right"]) == (left, right)]
            gains = [r["improvement_Wh"] for r in rs if r["improvement_Wh"] is not None]
            aggregate.append(dict(left=left, right=right, counts=dict(Counter(r["result"] for r in rs)),
                                  both_feasible=len(gains), mean_improvement_Wh=mean(gains) if gains else None,
                                  median_improvement_Wh=median(gains) if gains else None))
        predictions = []
        for (seed, arm), history in histories.items():
            if arm == BASELINE:
                continue
            for row in history[8:]:
                proposal, f = row["proposal"], row["feedback"]
                p = proposal.get("prediction") or {}
                fit = proposal.get("engineering_energy_fit") or {}
                constraint = f["constraints"].get("usable_energy")
                stop = verified_stop(row["worker_result"])
                predictions.append(dict(seed=seed, arm=arm, evaluation=row["evaluation"], candidate_id=row["candidate_id"],
                    p_usable_energy=p.get("p_usable_energy"), p_complete=p.get("p_complete"),
                    joint_log_score=p.get("joint_log_score"), partial_cruise=fit.get("partial_cruise"),
                    remaining_bounds=fit.get("remaining", {}).get("n_interval"), fallback=proposal.get("response_energy_fallback"),
                    actual_outcome=f["outcome"], actual_completion=f["completion"], actual_usable=f["usable"],
                    actual_energy_feasible=(constraint <= 0. if constraint is not None else False if stop else None),
                    actual_objective_Wh=f["objective_Wh"]))
        nested.csv_write(self.output / f"per_seed_{end}.csv", table)
        nested.csv_write(self.output / f"paired_{end}.csv", pairs)
        if predictions:
            nested.csv_write(self.output / f"predictions_{end}.csv", predictions)
        report = dict(status="complete", checkpoint=end, settled_total=len(self.rows), expected_calls=TOTAL,
                      peak_compute_workers=self.peak, reused_shared=48, original_online_reused=336,
                      results=table, paired_summary=aggregate, dataset_role="development")
        write(self.output / f"summary_{end}.json", report)
        if end == END:
            write(self.output / "report.json", report)
        return True

    def trajectory(self, seed, arm):
        from experiments.x57_response_risk_pilot.adapter import ResponseNative
        from ra_lsbo.x57_formal_native import TORCH_LOCK

        with TemporaryDirectory(dir=self.output, prefix="optimizer-") as temp:
            with TORCH_LOCK, self.slot():
                adapter = ResponseNative(self.problem, seed, self.initial[seed], Path(temp)/"native", mode=arm,
                                         hierarchy=self.plan["hierarchical_cruise"])
                accepted = adapter.optimizer.accepted
                excluded = set(self.plan["confirmation_exclusions"])
                adapter.optimizer.accepted = lambda point: self.problem.space.key(point) not in excluded and accepted(point)
            for position in range(9, END+1):
                with TORCH_LOCK, self.slot():
                    selected = adapter.response_ask(position)
                intent = self.output / "tasks" / f"{seed}/{arm}/{position:03d}/intent.json"
                if intent.is_file():
                    old = read(intent)
                    if any(digest(old[k]) != digest(v) for k, v in selected.items()):
                        raise RuntimeError(f"Exact proposal replay differed: {intent}")
                row = self.evaluate(seed, arm, position, selected)
                with TORCH_LOCK, self.slot():
                    adapter.tell(dict(row, arm=adapter.arm))

    def run(self):
        self.recover()
        with self.mutex:
            self.checkpoints()

        def guard(seed, arm):
            try:
                self.trajectory(seed, arm)
            except official.Halted:
                return
            except Exception as error:
                with self.mutex:
                    self.errors[f"{seed}/{arm}"] = f"{type(error).__name__}: {error}"
                    write(self.output / "errors.json", self.errors)
                    self.progress("running")
                traceback.print_exc()

        with ThreadPoolExecutor(max_workers=self.plan["workers"]) as pool:
            futures = [pool.submit(guard, seed, arm) for seed in SEEDS for arm in self.arms]
            for future in futures:
                future.result()
        complete = len(self.rows) == len(self.started) == self.expected_total and not self.errors and self.export(END)
        self.progress("complete" if complete else "paused" if self.halt.is_set() else "incomplete")
        return complete


def main():
    if sys.argv[1:2] == ["--physical-worker"]:
        execute(Path(sys.argv[2]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=official.WORKSPACE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--no-hierarchy", action="store_true", help="Run the optional non-hierarchical ablation")
    args = parser.parse_args()
    args.workspace = args.workspace.resolve()
    active = args.workspace / "runs/x57-response-risk-pilot-active.json"
    active.parent.mkdir(parents=True, exist_ok=True)
    if not any((args.output, args.resume, args.prepare_only)) and active.is_file():
        current = read(active)
        if not (Path(current["output"]) / "report.json").is_file():
            args.output, args.resume = Path(current["output"]), True
            args.no_hierarchy = not current["hierarchical_cruise"]
    if args.resume and (args.output is None or args.prepare_only):
        parser.error("--resume requires an existing --output")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")
    tag = "validation" if args.prepare_only else "online"
    output = (args.output or active.parent / f"x57-response-risk-pilot-{tag}-{stamp}").resolve()
    launcher = official.launcher_module()
    git = launcher.git
    code = git(ROOT, "rev-parse", "HEAD").decode().strip()
    env = {**os.environ, **dict.fromkeys(official.THREADS, "1"), "BLIS_NUM_THREADS": "1",
           "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with locked(args.workspace / ".x57-formal320.lock"):
        if not args.resume:
            output.mkdir(parents=True, exist_ok=False)
        problem, prereg, environment, overlay = official.prepare(output, args, launcher)
        config_sha = sha256(problem.config_path)
        # Validate this code revision on the workstation; the older tracked
        # frozen_validation.json comes from a different acquisition kernel.
        if not args.resume:
            import random
            import numpy as np
            from experiments.x57_response_risk_pilot.validate import validate
            if not __debug__:
                raise RuntimeError("Validation requires Python assertions (remove -O).")
            write(output / "validation_identity.json", dict(config_sha256=config_sha, mode="formal320_only",
                                                             code_sha=code))
            print("Running zero-call response GP parity and Formal320 validation", flush=True)
            rng, nrng = random.getstate(), np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[]):
                    validate(output, args.workspace, problem, FORMAL)
            finally:
                random.setstate(rng)
                np.random.set_state(nrng)
        validation = read(output / "validation.json")
        valid_id = read(output / "validation_identity.json")
        if (valid_id["code_sha"] != code or valid_id["config_sha256"] != config_sha
                or not validation["passed"] or validation["new_rcaide_calls"] != 0
                or not validation.get("posterior_parity_cases")):
            raise ValueError("Missing matching response GP validation")
        if args.prepare_only:
            print(validation, flush=True)
            return 0
        if git(ROOT, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError("Physical runs require committed code")
        launcher.ensure_commit(ROOT, ARCHIVE_SHA)
        initial = {seed: archive_rows(launcher, seed) for seed in SEEDS}
        identity = dict(batch_id=output.name, code_sha=code, seeds=list(SEEDS), arms=list(ARMS), baseline=BASELINE,
                        shared_archive=ARCHIVE_SHA, reused_shared=48, history_reused_for_training=0,
                        shared_hashes={str(seed): digest(rows) for seed, rows in initial.items()},
                        hierarchical_cruise=not args.no_hierarchy, new_calls=TOTAL, checkpoints=list(CHECKPOINTS),
                        budget_per_arm=BUDGET, mean_switch=33, distance_nmi=47.5, target_Wh=TARGET,
                        energy_cap_Wh=official.CAP_WH, config_sha256=config_sha, frozen_environment=environment,
                        worker_overlay_sha256=overlay, contract_id=problem.contract_id,
                        validation_sha256=sha256(output / "validation.json"), dataset_role="development",
                        workers=args.workers, confirmation_exclusions=official.exclusions(prereg), thread_settings={
                            key: env[key] for key in (*official.THREADS, "BLIS_NUM_THREADS")})
        plan_file = output / "run_plan.json"
        if args.resume:
            plan = read(plan_file)
            if any(digest(plan.get(k)) != digest(v) for k, v in identity.items()):
                raise ValueError("Resume requires the original code, archive, environment and settings")
        else:
            plan = dict(identity, created_at_utc=utc_now())
            write(plan_file, plan)
        write(active, dict(output=str(output), pid=os.getpid(), code_sha=code,
                           hierarchical_cruise=plan["hierarchical_cruise"]))
        print(f"X-57 response risk pilot | {code} | {output} | workers={args.workers}", flush=True)
        campaign = Campaign(output, plan, problem, env, initial, launcher)

        def stop(_signum, _frame):
            campaign.halt.set()

        for signum in (signal.SIGINT, signal.SIGBREAK):
            signal.signal(signum, stop)
        complete = campaign.run()
    if complete:
        from experiments.x57_response_risk_pilot.publish import publish
        print(f"Published response risk pilot {publish(output)}", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
