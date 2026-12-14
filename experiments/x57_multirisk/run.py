"""Case A paired direct vs residual stall GP, development budget 8+56."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from experiments.x57_five_method_paper.durable import execute, locked, read, write
if __name__ == "__main__" and sys.argv[1:2] == ["--physical-worker"]:
    execute(Path(sys.argv[2]))
    raise SystemExit(0)

from experiments.x57_response_risk_pilot import run as pilot
from experiments.x57_response_risk_pilot.run import (official, nested, digest, sha256, utc_now, SEEDS,
                                                      TOTAL, ARCHIVE_SHA, END, TARGET, CHECKPOINTS)
from experiments.x57_multirisk.adapter import ARMS, initialize, step
from experiments.x57_multirisk.report import describe, group_summary, sensitivity, compare, RESCREEN
from ra_lsbo.x57_residual import screened, LIMIT, CL_MAX_ABS, DELTA_MAX_ABS, DryStall
import torch

DEFAULT = official.WORKSPACE


def validate(problem, initial):
    known = [r for rows in initial.values() for r in rows if r["feedback"]["completion"]]
    if len(initial) != 6 or not known or any(len(rows) != 8 for rows in initial.values()):
        raise ValueError("Expected six sets of eight shared evaluations")
    prior = DryStall(problem.space)
    error = 0.
    for r in known:
        c = problem.candidate_class(**r["candidate"])
        x = torch.tensor(problem.space.unit(c), dtype=torch.double, requires_grad=True)
        y = prior(x)
        ref = r["worker_result"]["metrics"]["simplified_powered_lift"]["dry_stall_constraint"]
        if not torch.isfinite(torch.autograd.grad(y, x)[0]).all() or not abs(y.item()-ref) < 1e-7:
            raise ValueError("Dry prior mismatch")
        error = max(error, abs(y.item()-ref))
    from experiments.x57_response_risk_pilot.check_posterior import run_checks
    parity = run_checks()
    if not parity:
        raise ValueError("Missing energy posterior validation")
    return dict(passed=True, shared=48, completed=len(known), max_dry_error=error,
                energy_parity=parity, new_rcaide_calls=0)


class Campaign(pilot.Campaign):
    initializer = staticmethod(initialize)
    advance = staticmethod(step)
    arms = ARMS
    worker_entry = Path(__file__).resolve()
    initial_by_arm = dict.fromkeys(ARMS, 8)

    def update_best(self, row):
        super().update_best(screened(row))

    def trajectory(self, seed, arm):
        # One single-threaded optimizer per trajectory. It waits during its RCAIDE call.
        with TemporaryDirectory(dir=self.output, prefix="opt-") as tmp:
            params = (self.problem.base, self.problem.config_path, seed, self.initial[seed], tmp, arm,
                      self.plan["confirmation_exclusions"], self.problem.contract_id)
            with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=self.initializer, initargs=params) as pool:
                previous = None
                for i in range(9, END+1):
                    with self.slot():
                        proposal = pool.submit(self.advance, i, previous).result()
                    intent = self.output / "tasks" / f"{seed}/{arm}/{i:03d}/intent.json"
                    if intent.is_file():
                        old = read(intent)
                        if any(digest(old[k]) != digest(v) for k, v in proposal.items()):
                            raise RuntimeError(f"Resume proposal mismatch at {intent}")
                    previous = self.evaluate(seed, arm, i, proposal)
                with self.slot():
                    pool.submit(self.advance, None, previous).result()

    def export(self, end):
        table, data = [], []
        for seed in SEEDS:
            for arm in ARMS:
                history = self.initial[seed] + self.history(seed, arm, 9, end)
                if len(history) != end:
                    return False
                view = list(map(screened, history))
                summary = pilot.summarize(seed, arm, view)
                summary["quarantined_at"] = [r["evaluation"] for r in view if r["feedback"].get("stall_quarantine")]
                summary["fixed_history_only_mps"] = sensitivity(view)
                table.append(summary)
                data.extend(describe(seed, arm, view))
        pairs, aggregate = compare(table, end)
        nested.csv_write(self.output/f"per_seed_{end}.csv", table)
        nested.csv_write(self.output/f"paired_{end}.csv", pairs)
        if data:
            nested.csv_write(self.output/f"predictions_{end}.csv", data)
        report = dict(status="complete", checkpoint=end, expected_calls=TOTAL, settled_total=len(self.rows),
                      peak_compute_workers=self.peak, reused_shared=48, results=table, paired_summary=aggregate,
                      fixed_pool_effects=group_summary(data), dataset_role="development")
        write(self.output/f"summary_{end}.json", report)
        print(f"CHECKPOINT {end} {aggregate}", flush=True)
        if end == END and len(self.started) == len(self.rows) == TOTAL and not self.errors:
            write(self.output/"report.json", report)
        return True


def main(campaign_type=Campaign, label="multirisk"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.workspace = args.workspace.resolve()
    launcher = official.launcher_module()
    git = launcher.git
    code = git(ROOT, "rev-parse", "HEAD").decode().strip()
    output = args.workspace / "runs" / ("x57-"+label+"-"+code[:10])
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"X57 {label} {code} | {output} | workers={args.workers}", flush=True)
    with locked(args.workspace/".x57-formal320.lock"):
        if git(ROOT, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError("Use an unchanged checkout")
        output.mkdir(parents=True, exist_ok=True)
        if (output/"published.json").exists():
            print("Already published", read(output/"published.json"), flush=True)
            return 0
        problem, prereg, environment, overlay = official.prepare(output, args, launcher)
        launcher.ensure_commit(ROOT, ARCHIVE_SHA)
        initial = {seed: list(map(screened, pilot.archive_rows(launcher, seed))) for seed in SEEDS}
        identity = dict(code_sha=code, seeds=list(SEEDS), arms=list(campaign_type.arms), shared_archive=ARCHIVE_SHA,
                        shared_hashes={str(seed): digest(rows) for seed, rows in initial.items()},
                        reused_shared=48, new_calls=campaign_type.expected_total, initial_count=8, budget_setting=pilot.BUDGET,
                        checkpoints=list(CHECKPOINTS), end=END, mean_switch=33, hierarchical_cruise=True,
                        cruise_distance_nmi=47.5, stall_limit_mps=LIMIT, offline_only_mps=list(RESCREEN),
                        quarantine_abs_cl=CL_MAX_ABS, quarantine_abs_delta=DELTA_MAX_ABS,
                        target_Wh=TARGET, energy_cap_Wh=official.CAP_WH, config_sha256=sha256(problem.config_path),
                        frozen_environment=environment, worker_overlay_sha256=overlay, contract_id=problem.contract_id,
                        dataset_role="development", workers=args.workers, confirmation_exclusions=official.exclusions(prereg))
        if hasattr(campaign_type, "extend_plan"):
            campaign_type.extend_plan(identity, launcher)
        path = output/"run_plan.json"
        if path.exists():
            plan = read(path)
            if any(digest(plan.get(k)) != digest(v) for k, v in identity.items()):
                raise ValueError("Resume requires identical environment, data and code")
            if sha256(output/"validation.json") != plan["validation_sha256"]:
                raise ValueError("Validation record changed")
        else:
            write(output/"validation.json", validate(problem, initial))
            plan = dict(identity, validation_sha256=sha256(output/"validation.json"), created_at_utc=utc_now())
            write(path, plan)
        if args.prepare_only:
            print("VERIFIED_MULTIRISK_INPUTS", read(output/"validation.json"), flush=True)
            return 0
        if not (output/"report.json").exists():
            campaign = campaign_type(output, plan, problem, env, initial, launcher)
            for sig in (signal.SIGINT, signal.SIGBREAK):
                signal.signal(sig, lambda *_: campaign.halt.set())
            if not campaign.run():
                return 1
        from experiments.x57_response_risk_pilot.publish import publish
        print("VERIFIED_"+label.upper(), campaign_type.expected_total, publish(output, campaign_type.expected_total), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
