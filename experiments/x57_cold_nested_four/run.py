"""Fresh paired X-57 experiment with nested initialization and energy evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone, timedelta
import io
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.x57_five_method_paper import run as official
from experiments.x57_five_method_paper.durable import execute, locked, read, write
from ra_lsbo.budget import digest
from ra_lsbo.x57_cold_worker import sha256, utc_now

HERE = Path(__file__).resolve().parent
INITIAL = {"n8_sign": 8, "n8_interval": 8, "n16_sign": 16, "n16_interval": 16}
ARMS = tuple(INITIAL)
SEEDS = (501936311, 181639355, 1869184315, 797180914, 1232260920, 1724765496)
CHECKPOINTS = (8, 16, 32, 64)
END, BUDGET, TARGET = 64, 320, 47500
DEV_BRANCH = "dev/x57-cold-nested-four"
PLAN = HERE / "frozen_design.json"


def calls(end):
    return len(SEEDS) * (min(16, end) + sum(max(0, end-n) for n in INITIAL.values()))


def freeze(problem, prereg):
    excluded = set(official.exclusions(prereg))
    used = set(excluded)
    rosters = {}
    for seed in SEEDS:
        _, records, sampling = official.points(problem, seed, used, 16)
        used.update(r["candidate_id"] for r in records)
        rosters[str(seed)] = dict(records=records, sampling=sampling)
    return dict(seeds=list(SEEDS), initial_by_arm=INITIAL, rosters=rosters, distance_nmi=47.5,
                budget_per_arm=BUDGET, checkpoints=list(CHECKPOINTS), target_Wh=TARGET,
                terminal_cap_Wh=official.CAP_WH, expected_calls=calls(END), history_reused=0,
                confirmation_exclusions=sorted(excluded), config_sha256=sha256(problem.config_path),
                contract_id=problem.contract_id, mean_switch_evaluation=33,
                worker_manifest_sha256=digest(problem.source_hashes),
                max_single_thread_workers=12,
                seed_rule="SHA256 of X57-cold-nested-four-20261211/1 through /6, first 32 bits modulo 2**31-1",
                audit="For interval arms, active decisions at positions 9-16 only. Keep actual final pool and replace the fitted energy factor with its sign-only counterpart.",
                n16_at_8="Shared-prefix checkpoint only; active proposals start after all 16 observations.")


def rerank(adapter, candidates, scores, fitted, representation):
    import numpy as np
    import torch
    from ra_lsbo.x57_energy_stop import prefix_energy
    from ra_lsbo.x57_energy_surrogate import EnergyAcquisition, EnergyPosterior, energy_training_row

    engineering = getattr(fitted, "native", fitted) if getattr(fitted, "completion", None) is not None else fitted
    head = engineering.energy if isinstance(engineering, EnergyAcquisition) else engineering
    if not isinstance(head, EnergyPosterior):
        return {"status": "energy_head_unavailable"}
    points = [obs.candidate for obs in adapter.optimizer.observations]
    score = np.asarray(scores).reshape(-1)
    ids = [adapter.problem.space.key(point) for point in candidates]
    interval_rows = head.audit()["partial_observations"]
    if interval_rows:
        evidence = [energy_training_row(row, f"{row['evaluation']}:{row['candidate_id']}",
                    adapter.distance, prefix_energy, False)[0] for row in adapter.history]
        try:
            alternate = EnergyPosterior(representation, points, evidence, adapter.seed, (head.offset, head.scale))
            with torch.no_grad():
                features = representation.features(candidates)
                signed = score + (alternate.log_probability(features) - head.log_probability(features)).numpy().reshape(-1)
        except (np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            return {"status": "sign_fit_failed", "detail": str(error)}
    else:
        signed = score
    if not np.isfinite(signed).any():
        return {"status": "no_finite_sign_score"}
    if isinstance(fitted, EnergyPosterior):
        sign_index = max(range(len(ids)), key=lambda i: (signed[i], ids[i]))
    else:
        sign_index = int(np.argmax(np.where(np.isfinite(signed), signed, -np.inf)))
    return dict(status="paired", pool_sha256=digest([p.to_dict() for p in candidates]), pool_size=len(ids),
                sign_index=sign_index, ids=ids, designs=[p.to_dict() for p in candidates],
                interval_scores=[float(x) if np.isfinite(x) else None for x in score],
                sign_scores=[float(x) if np.isfinite(x) else None for x in signed])


def ask(adapter, arm, position):
    adapter.optimizer.settings.use_prior = position < 33
    capture = {}
    audited = arm.endswith("_interval") and 9 <= position <= 16
    if audited:
        adapter.final_audit = lambda *args: capture.update(rerank(adapter, *args))
    try:
        point, phase, info = adapter.ask()
    finally:
        adapter.final_audit = None
    if audited:
        status = capture.get("status", "no_final_pool")
        if status == "paired":
            selected_id = adapter.problem.space.key(point)
            index = capture["ids"].index(selected_id)
            other = capture["sign_index"]
            capture = dict(status=status, pool_sha256=capture["pool_sha256"], pool_size=capture["pool_size"],
                           changed=capture["ids"][other] != selected_id,
                           actual_id=selected_id, sign_id=capture["ids"][other], sign_candidate=capture["designs"][other],
                           interval_score_actual=capture["interval_scores"][index],
                           interval_score_sign=capture["interval_scores"][other],
                           sign_score_actual=capture["sign_scores"][index], sign_score_sign=capture["sign_scores"][other])
        info["same_pool_sign_audit"] = capture or {"status": status}
    return dict(candidate=point.to_dict(), phase=phase, proposal=dict(info, performance_gp_use_learned_mean=position < 33))


def csv_write(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)
    write(path, stream.getvalue().encode(), raw=True)


class Campaign(official.Campaign):
    worker_entry = HERE / "run.py"
    initial_by_arm = INITIAL
    expected_total = calls(END)

    def __init__(self, *args):
        super().__init__(*args)
        self.started = {task for task, event in self.seen_events if event == "worker_started"}
        self.progress("running")

    def progress(self, status, recent=None):
        write(self.output / "progress.json", dict(status=status, settled=len(self.rows), started=len(self.started),
              planned=self.expected_total, active_slots=self.active, workers=self.plan["workers"],
              elapsed_seconds=round(monotonic()-self.clock), peak_slots=self.peak,
              recent=recent, errors=self.errors, updated_at_utc=utc_now()))

    def event(self, row):
        super().event(row)
        if row["event"] == "worker_started":
            with self.mutex:
                self.started.add(row["task_id"])
        with self.mutex:
            self.progress("running", {key: row[key] for key in ("seed", "arm", "evaluation", "event")})

    def checkpoints(self):
        for end in CHECKPOINTS:
            if end not in self.exported and len(self.rows) >= calls(end) and self.export(end):
                self.exported.add(end)

    def arm_rows(self, seed, arm, end):
        n = INITIAL[arm]
        return self.history(seed, "shared", 1, min(n, end)) + (self.history(seed, arm, n+1, end) if end > n else [])

    def export(self, end):
        table, paired, audits = [], [], []
        zero = []
        for seed in SEEDS:
            shared = self.history(seed, "shared", 1, 8)
            if len(shared) != 8:
                return False
            initial8 = sum(row["feedback"]["usable"] for row in shared)
            if initial8 == 0:
                zero.append(seed)
            endpoints = {}
            for arm, n in INITIAL.items():
                rows = self.arm_rows(seed, arm, end)
                if len(rows) != end:
                    return False
                feasible = [row for row in rows if row["feedback"]["usable"]]
                first = feasible[0]["evaluation"] if feasible else None
                qualities = [row["evaluation"] for row in feasible if row["feedback"]["objective_Wh"] <= TARGET]
                lower = [row for row in rows if row["proposal"].get("engineering_energy_fit", {}).get("partial_observations")]
                counts = [len(row["proposal"]["engineering_energy_fit"]["partial_observations"]) for row in lower]
                best = min((row["feedback"]["objective_Wh"] for row in feasible), default=None)
                online = [row for row in rows if row["arm"] != "shared"]
                began, finished = rows[0]["started_at_utc"], rows[-1]["finished_at_utc"]
                wall = (datetime.fromisoformat(finished) - datetime.fromisoformat(began)).total_seconds()
                endpoints[arm] = best
                table.append(dict(seed=seed, arm=arm, evaluation=end, common8_feasible=initial8,
                                  initial_n=n, first_feasible=first, no_feasible=first is None, best_Wh=best,
                                  first_target=next(iter(qualities), None), initial_target=any(i <= n for i in qualities),
                                  first_online_target=next((i for i in qualities if i > n), None),
                                  online_new_target=bool(qualities and qualities[0] > n),
                                  first_active_fit_with_partial=lower[0]["evaluation"] if lower else None,
                                  max_fitted_partial=max(counts, default=0), fitted_partial_sum=sum(counts),
                                  distinct_interval_lower_bounds_fitted=len({o["evidence_id"] for row in lower
                                      for o in row["proposal"]["engineering_energy_fit"]["partial_observations"] if o["lower"] > 0}),
                                  logical_calls=len(rows), shared_calls_attributed=len(rows)-len(online),
                                  new_online_calls=len(online), wall_seconds=wall,
                                  worker_seconds=sum(row["elapsed_seconds"] for row in rows)))
                for row in online:
                    audit = row["proposal"].get("same_pool_sign_audit")
                    if audit:
                        actual = row["feedback"]
                        audits.append(dict(seed=seed, arm=arm, evaluation=row["evaluation"], **audit,
                                           interval_actual_outcome=actual["outcome"],
                                           interval_actual_Wh=actual["objective_Wh"],
                                           sign_actual_outcome=actual["outcome"] if audit.get("changed") is False else None,
                                           sign_actual_Wh=actual["objective_Wh"] if audit.get("changed") is False else None))
            for i, left in enumerate(ARMS):
                for right in ARMS[:i]:
                    a, b = endpoints[left], endpoints[right]
                    ka, kb = (a is None, a or 0), (b is None, b or 0)
                    paired.append(dict(seed=seed, evaluation=end, common8_feasible=initial8, left=left, right=right,
                                       left_Wh=a, right_Wh=b, delta_Wh=a-b if a is not None and b is not None else None,
                                       result="win" if ka < kb else "loss" if ka > kb else "tie"))
        groups = [dict(arm=arm, common8_feasible=k, n=len(group), no_feasible=sum(r["no_feasible"] for r in group),
                       initial_target=sum(r["initial_target"] for r in group), new_online_target=sum(r["online_new_target"] for r in group))
                  for arm in ARMS for k in sorted({r["common8_feasible"] for r in table})
                  for group in [[r for r in table if r["arm"] == arm and r["common8_feasible"] == k]]]
        csv_write(self.output / f"per_seed_{end}.csv", table)
        csv_write(self.output / f"paired_{end}.csv", paired)
        if audits:
            csv_write(self.output / f"sign_rerank_{end}.csv", audits)
        summary = dict(checkpoint=end, status="complete", expected_checkpoint_calls=calls(end),
                       settled_total=len(self.rows), common8_zero_feasible_n=len(zero), common8_zero_feasible_seeds=zero,
                       zero_subgroup_note=None if zero else "No seed had zero feasible designs at evaluation 8.",
                       arm_groups=groups, peak_compute_workers=self.peak, results=table)
        write(self.output / f"summary_{end}.json", summary)
        if end == END:
            write(self.output / "report.json", summary)
        return True

    def native(self, seed, arm, initial):
        from ra_lsbo.x57_formal_native import FormalNative, TORCH_LOCK
        native_arm = "ra_lsbo_energy_" + arm.split("_")[1]
        with TemporaryDirectory(dir=self.output, prefix="optimizer-") as temp:
            with TORCH_LOCK, self.slot():
                adapter = FormalNative(self.problem, native_arm, seed, initial, Path(temp)/"native")
                accepted = adapter.optimizer.accepted
                excluded = set(self.plan["confirmation_exclusions"])
                adapter.optimizer.accepted = lambda point: self.problem.space.key(point) not in excluded and accepted(point)
            for position in range(INITIAL[arm]+1, END+1):
                with TORCH_LOCK, self.slot():
                    selected = ask(adapter, arm, position)
                folder = self.output / "tasks" / f"{seed}/{arm}/{position:03d}"
                intent = folder / "intent.json"
                if intent.exists():
                    prior = read(intent)
                    if any(digest(prior[k]) != digest(selected[k]) for k in selected):
                        raise RuntimeError(f"Replay differs from the frozen proposal at {folder}")
                row = self.evaluate(seed, arm, position, selected)
                with TORCH_LOCK, self.slot():
                    adapter.tell(dict(row, arm=native_arm))

    def run(self):
        self.recover()
        with self.mutex:
            self.checkpoints()

        def guard(label, handler, *args):
            if self.halt.is_set():
                return
            try:
                handler(*args)
            except official.Halted:
                return
            except Exception as error:
                with self.mutex:
                    self.errors[label] = f"{type(error).__name__}: {error}"
                    write(self.output / "errors.json", self.errors)
                    self.progress("running")
                traceback.print_exc()

        with ThreadPoolExecutor(max_workers=self.plan["workers"]) as pool:
            futures = []
            for position in range(1, 17):
                for seed in SEEDS:
                    record = self.plan["rosters"][str(seed)]["records"][position-1]
                    proposal = dict(candidate=record["candidate"], phase="formal_shared_initial", proposal={})
                    futures.append(pool.submit(guard, f"{seed}/shared/{position}", self.evaluate,
                                               seed, "shared", position, proposal))
            for future in futures:
                future.result()
        with ThreadPoolExecutor(max_workers=len(SEEDS)*len(ARMS)) as pool:
            futures = [pool.submit(guard, f"{seed}/{arm}", self.native, seed, arm, initial)
                       for seed in SEEDS for arm, n in INITIAL.items()
                       for initial in [self.history(seed, "shared", 1, n)] if len(initial) == n]
            for future in futures:
                future.result()
        complete = len(self.rows) == calls(END) and len(self.started) == calls(END) and not self.errors and self.export(END)
        self.progress("complete" if complete else "paused" if self.halt.is_set() else "incomplete")
        return complete


def preflight(output, workspace, problem, plan):
    import torch
    from ra_lsbo.x57_energy_stop import prefix_energy
    from ra_lsbo.x57_energy_surrogate import energy_training_row
    from ra_lsbo.x57_formal_native import FormalNative

    assert [calls(i) for i in CHECKPOINTS] == [48, 192, 576, 1344]
    for roster in plan["rosters"].values():
        rows = roster["records"]
        assert len(rows) == 16 and len({r["candidate_id"] for r in rows}) == 16
        assert len({r["layout"] for r in rows[:8]}) == 2
        assert all(rows[:n][0]["layout"] == rows[:n][2]["layout"] for n in (8,16))
    archive = workspace / "runs/x57-formal320-fresh-20261130-140519/tasks/104729/shared"
    history = [read(archive / f"{i:03d}/settled.json") for i in range(1, 17)]
    energy_stop = next(row for row in history if row["feedback"]["outcome"] == "engineering_energy_stop")
    interval, _ = energy_training_row(energy_stop, "test", 47.5, prefix_energy, True)
    sign, _ = energy_training_row(energy_stop, "test", 47.5, prefix_energy, False)
    assert interval.kind == sign.kind == "interval" and interval.lower > 0 and sign.lower == 0
    no_evidence = dict(energy_stop, feedback={**energy_stop["feedback"], "outcome": "numerical_nonconvergence"},
                       worker_result={"status": "mission_not_converged"})
    assert all(energy_training_row(no_evidence, "test", 47.5, prefix_energy, mode)[0].kind == "missing" for mode in (True, False))
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=output) as directory:
        directory = Path(directory)
        for arm, n in INITIAL.items():
            native_arm = "ra_lsbo_energy_" + arm.split("_")[1]
            outcomes = []
            for replay, supplied in enumerate((history, history[:8] + list(reversed(history[8:])) if n == 8 else history)):
                adapter = FormalNative(problem, native_arm, history[0]["seed"], supplied[:n], directory / f"{arm}-{replay}")
                assert adapter.settings.budget == BUDGET and len(adapter.history) == n
                first = ask(adapter, arm, n+1)
                point = problem.candidate_class(**first["candidate"])
                assert not official.violations(problem.problem.precheck(point))
                if arm == "n8_interval":
                    assert first["proposal"]["same_pool_sign_audit"]["status"] == "paired"
                adapter.tell(dict(energy_stop, candidate=first["candidate"], candidate_id=problem.space.key(point),
                                  arm=native_arm, evaluation=n+1, online=1, phase=first["phase"], proposal=first["proposal"]))
                second = ask(adapter, arm, n+2)
                outcomes.append((first, second))
            assert outcomes[0] == outcomes[1], arm
        folder = directory / "mock"
        folder.mkdir()
        write(folder / "intent.json", dict(seed=SEEDS[0]))
        execute(folder, mock=True)
        receipt = read(folder / "started.json")
        execute(folder, mock=True)
        assert read(folder / "started.json") == receipt and read(folder / "response.json")["status"] == "test_response"
        (folder / "response.json").unlink()
        execute(folder, mock=True)
        assert not (folder / "response.json").exists()
    result = dict(passed=True, new_rcaide_calls=0, checks=["budget and roster", "history isolation",
                  "energy mapping and numerical missingness", "same-pool sign reranking",
                  "exact proposal replay after tell", "durable dispatch guard"])
    write(output / "preflight.json", result)
    print(result, flush=True)


def main():
    if sys.argv[1:2] == ["--physical-worker"]:
        execute(Path(sys.argv[2]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=official.WORKSPACE)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--freeze", action="store_true")
    modes.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--publish-on-completion", dest="publish", action="store_true", default=True)
    parser.add_argument("--no-publish", dest="publish", action="store_false")
    args = parser.parse_args()
    args.workspace = args.workspace.resolve()
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")
    active = args.workspace / "runs/x57-cold-nested-four-active.json"
    if not any((args.output, args.resume, args.freeze, args.prepare_only)) and active.is_file():
        candidate = Path(read(active)["output"])
        if not (candidate / "report.json").is_file():
            args.resume, args.output = True, candidate
    if args.resume and args.output is None:
        parser.error("--resume requires --output")
    tag = "preflight" if args.prepare_only or args.freeze else "fresh"
    output = (args.output or args.workspace / "runs" / f"x57-cold-nested-four-{tag}-{stamp}").resolve()
    launcher = official.launcher_module()
    git = launcher.git
    code = git(ROOT, "rev-parse", "HEAD").decode().strip()
    env = {**os.environ, **dict.fromkeys(official.THREADS, "1"), "BLIS_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    active.parent.mkdir(parents=True, exist_ok=True)
    with locked(args.workspace / ".x57-formal320.lock"):
        if not args.resume:
            output.mkdir(parents=True, exist_ok=False)
        problem, prereg, environment, overlay = official.prepare(output, args, launcher)
        frozen = freeze(problem, prereg)
        if args.freeze:
            write(PLAN, frozen)
            print(f"Frozen {len(SEEDS)*16} initial candidates in {PLAN}", flush=True)
            return 0
        if digest(read(PLAN)) != digest(frozen):
            raise ValueError("Checked-in rosters do not match the frozen problem and sampling rules")
        if args.prepare_only:
            preflight(output, args.workspace, problem, frozen)
            return 0
        if git(ROOT, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError("Physical runs require committed code")
        identity = dict(frozen, mode="physical", batch_id=output.name, code_sha=code, workers=args.workers,
                        worker_overlay_sha256=overlay, environment=environment,
                        thread_settings={k: env[k] for k in (*official.THREADS, "BLIS_NUM_THREADS")})
        plan_path = output / "run_plan.json"
        if args.resume:
            plan = read(plan_path)
            if any(digest(plan.get(k)) != digest(v) for k, v in identity.items()):
                raise ValueError("The running batch requires its original code, environment and worker cap")
        else:
            plan = dict(identity, created_at_utc=utc_now())
            write(plan_path, plan)
        write(active, dict(output=str(output), code_sha=code, pid=os.getpid()))
        print(f"X-57 four arms | {code} | {output} | workers={args.workers}", flush=True)
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        campaign = Campaign(output, plan, problem, env)

        def stop(_signum, _frame):
            campaign.halt.set()

        for signum in (signal.SIGINT, signal.SIGBREAK):
            signal.signal(signum, stop)
        complete = campaign.run()
    if complete and args.publish:
        from experiments.x57_cold_nested_four.publish import publish
        print(f"Published {publish(output)}", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
