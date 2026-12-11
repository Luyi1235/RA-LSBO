"""Run the fresh, five-method X-57 Formal320 experiment on Windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import BoundedSemaphore, Event, Lock
from time import monotonic, sleep
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")
for name in THREADS:
    os.environ[name] = "1"

from experiments.x57_five_method_paper.baselines import Baseline, GA, RANDOM
from experiments.x57_five_method_paper.durable import execute, locked, read, write
from ra_lsbo.budget import digest
from ra_lsbo.x57_cold_feedback import normalize
from ra_lsbo.x57_cold_sampling import violations
from ra_lsbo.x57_cold_worker import sha256, utc_now
from ra_lsbo.x57_energy_stop import CAP_WH
from ra_lsbo.x57_live import X57LiveProblem
from run_x57_cold_start_debug import verify_environment
from run_x57_five_arm import ExternalService, COLD_EXTERNAL, TIMEOUT
from run_x57_engineering_energy_pilot import points

RA = "ra_lsbo_energy_interval"
ARMS = (RA, *COLD_EXTERNAL, "random_search", "mixed_variable_ga")
SEEDS = (104729, 130363, 155921, 196613, 230003, 262147)
INITIAL, BUDGET, TARGET = 32, 320, 47500
CHECKPOINTS = (32, 48, 64, 128, 256, 320)
WORKSPACE = Path("D:/RA-LSBO")
ENTRY = Path(__file__).resolve()


def calls(end):
    return len(SEEDS) * (INITIAL + len(ARMS) * (end - INITIAL))


def launcher_module():
    script = ROOT / "results/x57-47p5-five-arm-checkpoint16/launcher/run.py"
    spec = importlib.util.spec_from_file_location("formal_worker_environment", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(output, args, launcher):
    workspace = args.workspace
    prefix = launcher.QUALIFICATION_DIR
    relevant = launcher.QUALIFICATION_INPUTS
    identities = {name: relevant[name] for name in (
        f"{prefix}/preregistered_47_5.json", f"{prefix}/physical/configs/distance_47.5.json", f"{prefix}/physical/report.json")}
    reference = launcher.prepare_inputs(workspace / "x57-cold-start",
                                        workspace / "x57-cold-debug-publish/results",
                                        workspace / "x57-native-doe64-inputs" / launcher.QUALIFICATION_SHA,
                                        launcher.QUALIFICATION_SHA, identities)
    reference /= prefix
    qualification_path = workspace / "x57-qualification-v1-final/qualification_plan.json"
    if not launcher.matches(qualification_path, launcher.PHYSICAL_PLAN_HASH):
        raise ValueError("Qualification plan hash changed")
    qualification = read(qualification_path)
    prereg = read(reference / "preregistered_47_5.json")
    prereg["confirmation"] = read(reference / "physical/report.json")["confirmation"]
    config = output / "distance_47.5.json"
    if not config.exists():
        write(config, (reference / "physical/configs/distance_47.5.json").read_bytes(), raw=True)
    if sha256(config) != prereg["config_sha256"]:
        raise ValueError("Mission config hash changed")
    problem = X57LiveProblem(qualification_path.parent / "physical-base", config, output / "unused")
    overlay = sha256(ROOT / "run_x57_energy_stop_worker.py")
    if (problem.source_hashes != qualification["worker"]["worker_sha256"]
            or digest(problem.source_hashes) != prereg["worker_manifest_sha256"]
            or overlay != prereg["worker_overlay_sha256"]
            or problem.config["mission"]["cruise_distance_nmi"] != 47.5
            or CAP_WH != prereg["frozen_evaluation_rules"]["terminal_energy_cap_Wh"] or TARGET != 47500):
        raise ValueError("Frozen X-57 contract changed")
    environment = verify_environment(problem, qualification)
    return problem, prereg, environment, overlay


def exclusions(prereg):
    members = prereg.get("confirmation")
    if isinstance(members, list) and all(isinstance(row, dict) and "candidate_id" in row for row in members):
        result = sorted({row["candidate_id"] for row in members})
    else:
        result = sorted(prereg.get("confirmation_candidate_ids", []))
    if len(result) != 4:
        raise ValueError("Expected four preregistered candidate identities")
    return result


class Halted(Exception):
    pass


class Campaign:
    worker_entry = ENTRY
    initial_by_arm = dict.fromkeys(ARMS, INITIAL)
    expected_total = calls(BUDGET)

    def __init__(self, output, plan, problem, env):
        self.output, self.plan, self.problem, self.env = output, plan, problem, env
        self.slots = BoundedSemaphore(plan["workers"])
        self.mutex = Lock()
        self.halt = Event()
        self.clock = monotonic()
        self.active = self.peak = 0
        self.rows, self.seen_events, self.errors = {}, set(), {}
        self.exported = set()
        self.ledger = output / "calls.jsonl"
        events = []
        for pattern in ("intent.json", "started.json", "settled.json"):
            events.extend(read(path) for path in output.glob(f"tasks/*/*/*/{pattern}"))
        events.sort(key=lambda event: (event["task_id"], ("dispatch_intent", "worker_started", "settled").index(event["event"])))
        write(self.ledger, "".join(json.dumps(event, allow_nan=False) + "\n" for event in events).encode(), raw=True)
        for row in events:
            self.seen_events.add((row["task_id"], row["event"]))
            if row["event"] == "settled":
                self.rows[row["task_id"]] = row

    @contextmanager
    def slot(self):
        with self.slots:
            if self.halt.is_set():
                raise Halted()
            with self.mutex:
                self.active += 1
                self.peak = max(self.peak, self.active)
            try:
                yield
            finally:
                with self.mutex:
                    self.active -= 1

    def event(self, row):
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
            print(f"formal320 seed={row['seed']} arm={row['arm']} evaluation={row['evaluation']} "
                  f"{row['event']} settled={len(self.rows)}/{self.expected_total} "
                  f"workers={self.active}/{self.plan['workers']} elapsed={monotonic() - self.clock:.0f}s",
                  flush=True)
            if row["event"] == "settled" and row["feedback"]["outcome"] != "infrastructure_error":
                self.checkpoints()

    def settle(self, folder):
        stored = folder / "settled.json"
        if stored.exists():
            return read(stored)
        started_path, response = folder / "started.json", folder / "response.json"
        if not started_path.exists() or not response.exists():
            raise RuntimeError(f"Missing durable start or response for {folder}")
        started, raw = read(started_path), read(response)
        self.event(started)
        feedback = normalize(raw, self.problem.required_constraints, started["precheck"], "rcaide")
        row = dict(started, event="settled", feedback=feedback, worker_result=raw,
                   finished_at_utc=utc_now(), response_sha256=sha256(response),
                   elapsed_seconds=raw.get("elapsed_seconds", 0.0))
        write(stored, row)
        self.event(row)
        return row

    def recover(self):
        # Let surviving children finish before opening new slots. A lock is released by Windows on exit.
        for folder in sorted(path.parent for path in self.output.glob("tasks/*/*/*/intent.json")):
            if (folder / "settled.json").exists():
                continue
            deadline = monotonic() + TIMEOUT
            while True:
                try:
                    with locked(folder / "worker.lock"):
                        if (folder / "response.json").exists():
                            self.settle(folder)
                        break
                except PermissionError:
                    if monotonic() >= deadline:
                        raise TimeoutError(f"Worker still owns {folder}")
                    sleep(1)

    def evaluate(self, seed, arm, position, proposal):
        task = f"{seed}/{arm}/{position:03d}"
        folder = self.output / "tasks" / task
        stored, intent, started = (folder / f"{name}.json" for name in ("settled", "intent", "started"))
        point = self.problem.candidate_class(**proposal["candidate"])
        checks = self.problem.problem.precheck(point)
        candidate_id = self.problem.space.key(point)
        if (proposal["candidate"] != self.problem.canonical(proposal["candidate"]) or violations(checks)
                or candidate_id in self.plan["confirmation_exclusions"]):
            raise ValueError(f"Invalid proposal for {task}")
        context = dict(task_id=task, call_id=task, source_id=task, seed=seed, arm=arm, evaluation=position,
                       online=0 if arm == "shared" else position - self.initial_by_arm[arm], phase=proposal["phase"],
                       candidate=proposal["candidate"], candidate_id=candidate_id, precheck=checks,
                       proposal=proposal["proposal"], backend="rcaide", worker_dir=str(folder))
        if intent.exists():
            prior = read(intent)
            if any(prior[k] != context[k] for k in ("candidate_id", "candidate", "phase", "task_id")):
                raise RuntimeError(f"Proposal identity changed at {task}")
        if stored.exists():
            row = read(stored)
        else:
            with self.slot():
                if (folder / "response.json").exists():
                    row = self.settle(folder)
                elif started.exists():
                    raise RuntimeError(f"Started call has no verified response. Preserved without redispatch: {task}")
                else:
                    self.problem.verify_frozen()
                    folder.mkdir(parents=True, exist_ok=True)
                    write(folder / "request.json", dict(candidate=context["candidate"], config=self.problem.config))
                    row_intent = dict(context, event="dispatch_intent", charged=False)
                    write(intent, row_intent)
                    self.event(row_intent)
                    with (folder / "solver.log").open("ab") as log:
                        child = subprocess.Popen([sys.executable, "-B", "-u", "-X", "faulthandler", str(self.worker_entry),
                                                  "--physical-worker", str(folder)], cwd=self.problem.base,
                                                 env=self.env, stdout=log, stderr=subprocess.STDOUT,
                                                 creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                        try:
                            deadline = monotonic() + TIMEOUT
                            while child.poll() is None:
                                if started.exists():
                                    self.event(read(started))
                                if monotonic() >= deadline:
                                    child.kill()
                                    child.wait()
                                    raise TimeoutError(f"Preserved started task after timeout: {task}")
                                sleep(.25)
                            row = self.settle(folder)
                        except BaseException:
                            # A surviving child can write its response after this coordinator stops.
                            raise
        if row["feedback"]["outcome"] == "infrastructure_error":
            raise RuntimeError(f"Saved infrastructure failure: {task}: {row['worker_result'].get('status')}")
        return row

    def checkpoints(self):
        for end in CHECKPOINTS:
            if end in self.exported or len(self.rows) < calls(end):
                continue
            anchors = [(seed, "shared", INITIAL) for seed in SEEDS]
            if end > INITIAL:
                anchors += [(seed, arm, end) for seed in SEEDS for arm in ARMS]
            if all(f"{seed}/{arm}/{i:03d}" in self.rows for seed, arm, i in anchors):
                if self.export(end, partial=False):
                    self.exported.add(end)

    def export(self, end, partial):
        table, traces, zero = [], {}, []
        complete = True
        for seed in SEEDS:
            initial = self.history(seed, "shared", 1, INITIAL)
            initial_feasible = sum(r["feedback"]["usable"] for r in initial)
            if len(initial) == INITIAL and initial_feasible == 0:
                zero.append(seed)
            for arm in ARMS:
                history = initial + self.history(seed, arm, INITIAL + 1, end)
                feasible = [r for r in history if r["feedback"]["usable"]]
                target = next((r for r in feasible if r["feedback"]["objective_Wh"] <= TARGET), {})
                best = min(feasible, key=lambda r: r["feedback"]["objective_Wh"], default={})
                table.append(dict(seed=seed, arm=arm, available=len(history), initial_feasible=initial_feasible,
                                  first_feasible=(feasible[0]["evaluation"] if feasible else None),
                                  first_feasible_id=(feasible[0]["candidate_id"] if feasible else None),
                                  first_target=target.get("evaluation"), first_target_id=target.get("candidate_id"),
                                  best_Wh=best.get("feedback", {}).get("objective_Wh")))
                traces[f"{seed}/{arm}"] = [dict(evaluation=r["evaluation"], candidate_id=r["candidate_id"],
                                               **r["feedback"]) for r in history]
                complete = complete and len(history) == end
        if not complete and not partial:
            return False
        label = f"{end}" if complete else "partial"
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
        write(self.output / f"paired_{label}.csv", buffer.getvalue().encode(), raw=True)
        summary = dict(checkpoint=end, status="complete" if complete else "partial",
                       history_reused=0, expected_calls=calls(end), settled_total=len(self.rows),
                       initialization_zero_feasible_seeds=zero, initialization_zero_feasible_n=len(zero),
                       initialization_zero_feasible_note=None if zero else "No seed can test first-feasible speed in this subgroup",
                       peak_compute_workers=self.peak, errors=self.errors, results=table)
        write(self.output / f"summary_{label}.json", summary)
        if complete and end == BUDGET or partial:
            write(self.output / "report.json", dict(summary, trajectories=traces))
        return complete

    def history(self, seed, arm, start, end):
        good = []
        for i in range(start, end + 1):
            row = self.rows.get(f"{seed}/{arm}/{i:03d}")
            if row is None or row["feedback"]["outcome"] == "infrastructure_error":
                break
            good.append(row)
        return good

    def baseline(self, seed, arm, initial):
        genetic = arm == ARMS[-1]
        baseline = Baseline(self.problem, seed, initial, self.plan["confirmation_exclusions"], genetic)
        out = self.output / "optimizers" / str(seed) / arm
        out.mkdir(parents=True, exist_ok=True)
        size = GA["population"] if genetic else 1
        for position in range(INITIAL + 1, BUDGET + 1, size):
            with self.slot():
                proposals = [dict(item, phase=arm) for item in baseline.propose(min(size, BUDGET - position + 1))]
            pending = out / f"{position:03d}.json"
            frozen = dict(proposals=proposals, state=baseline.state(), evaluation=position)
            if pending.exists():
                if read(pending) != frozen:
                    raise RuntimeError(f"Baseline replay changed a frozen generation: {pending}")
            else:
                write(pending, frozen)
            rows = [self.evaluate(seed, arm, position + offset, p) for offset, p in enumerate(proposals)]
            baseline.tell_generation(rows)

    def native(self, seed, initial):
        from tempfile import TemporaryDirectory

        from ra_lsbo.x57_formal_native import FormalNative, TORCH_LOCK

        with TemporaryDirectory(dir=self.output, prefix="native-") as directory:
            with TORCH_LOCK, self.slot():
                adapter = FormalNative(self.problem, RA, seed, initial, Path(directory) / "optimizer")
            for position in range(INITIAL + 1, BUDGET + 1):
                with TORCH_LOCK, self.slot():
                    adapter.optimizer.settings.use_prior = position < 33
                    point, phase, info = adapter.ask()
                row = self.evaluate(seed, RA, position,
                                    dict(candidate=point.to_dict(), phase=phase,
                                         proposal=dict(info, performance_gp_use_learned_mean=position < 33)))
                with TORCH_LOCK, self.slot():
                    adapter.tell(row)

    def external(self, seed, arm, initial, service, gate):
        def rpc(op, **kwargs):
            with gate, self.slot():
                return service.rpc(op, seed=seed, **kwargs)

        rpc("init", initial=initial)
        try:
            for position in range(INITIAL + 1, BUDGET + 1):
                candidate, proposal = rpc("ask")
                row = self.evaluate(seed, arm, position, dict(candidate=candidate, phase=arm, proposal=proposal))
                rpc("tell", row=row)
        finally:
            with gate:
                service.rpc("drop", seed=seed)

    def run(self, services):
        gates = {arm: Lock() for arm in services}
        self.recover()
        with self.mutex:
            self.checkpoints()

        def guard(label, function, *args):
            try:
                if not self.halt.is_set():
                    return function(*args)
            except Halted:
                return None
            except Exception as error:
                with self.mutex:
                    self.errors[label] = f"{type(error).__name__}: {error}"
                    write(self.output / "errors.json", self.errors)
                    traceback.print_exc()

        with ThreadPoolExecutor(max_workers=self.plan["workers"]) as pool:
            futures = []
            for position in range(1, INITIAL + 1):
                for seed in SEEDS:
                    record = self.plan["rosters"][str(seed)]["records"][position - 1]
                    proposal = dict(candidate=record["candidate"], phase="formal_shared_initial",
                                    proposal=dict(frozen_task=f"{seed}/shared/{position:03d}"))
                    futures.append(pool.submit(guard, f"{seed}/shared/{position}", self.evaluate,
                                               seed, "shared", position, proposal))
            for future in futures:
                future.result()
        with ThreadPoolExecutor(max_workers=len(SEEDS) * len(ARMS)) as pool:
            futures = []
            for seed in SEEDS:
                initial = self.history(seed, "shared", 1, INITIAL)
                if len(initial) != INITIAL:
                    continue
                for arm in ARMS:
                    if arm == RA:
                        function, params = self.native, (seed, initial)
                    elif arm in services:
                        function, params = self.external, (seed, arm, initial, services[arm], gates[arm])
                    else:
                        function, params = self.baseline, (seed, arm, initial)
                    futures.append(pool.submit(guard, f"{seed}/{arm}", function, *params))
            for future in futures:
                future.result()
        complete = self.export(BUDGET, partial=True)
        return complete and len(self.rows) == calls(BUDGET) and not self.errors



def seed_audit(workspace):
    hits = []
    candidates = list(workspace.glob("x57-*/run_plan.json"))
    candidates += list((ROOT / "results").glob("x57-*/run_plan.json"))
    for path in sorted(candidates):
        plan = read(path)
        overlap = sorted(set(plan.get("seeds", ())) & set(SEEDS))
        if overlap:
            hits.append(dict(path=str(path), seeds=overlap, distance_nmi=plan.get("distance_nmi"),
                             prefix_distances=sorted({r["distance_nmi"] for r in plan.get("prefix_tasks", [])
                                                      if "distance_nmi" in r})))
    return hits


def preflight(campaign, services):
    from tempfile import TemporaryDirectory
    from ra_lsbo.x57_formal_native import FormalNative

    assert (calls(32), calls(64), calls(320)) == (192, 1152, 8832)
    problem, plan = campaign.problem, campaign.plan
    for seed in SEEDS:
        records = plan["rosters"][str(seed)]["records"]
        assert len(records) == 32 and len({r["candidate_id"] for r in records}) == 32
        initial = []
        for record in records:
            pos = record["position"]
            raw = dict(status="mission_not_converged", solver_success=False)
            initial.append(dict(seed=seed, arm="shared", evaluation=pos, online=0, charged=True,
                                candidate=record["candidate"], candidate_id=record["candidate_id"],
                                call_id=f"test/{seed}/{pos}", precheck=record["precheck"], proposal={}, worker_result=raw,
                                worker_dir=str(campaign.output), elapsed_seconds=0.0,
                                feedback=normalize(raw, problem.required_constraints, record["precheck"], "mock")))
        for arm in ARMS[-2:]:
            adapter = Baseline(problem, seed, initial, plan["confirmation_exclusions"], arm == ARMS[-1])
            proposals = adapter.propose(32)
            replay = Baseline(problem, seed, initial, plan["confirmation_exclusions"], arm == ARMS[-1])
            assert replay.propose(32) == proposals and replay.state() == adapter.state()
            for item in proposals:
                point = problem.candidate_class(**item["candidate"])
                assert problem.canonical(item["candidate"]) == item["candidate"]
                assert not violations(problem.problem.precheck(point))
        if seed == SEEDS[0]:
            for arm, service in services.items():
                service.rpc("init", seed=seed, initial=initial)
                point, _ = service.rpc("ask", seed=seed)
                assert not violations(problem.precheck(point)), arm
                service.rpc("drop", seed=seed)
            with TemporaryDirectory(dir=campaign.output) as directory:
                adapter = FormalNative(problem, RA, seed, initial, Path(directory) / "native")
                assert len(adapter.history) == 32 and adapter.settings.budget == 320
                adapter.optimizer.settings.use_prior = False
                point, _, _ = adapter.ask()
                assert not violations(problem.precheck(point.to_dict()))
    with TemporaryDirectory(dir=campaign.output) as directory:
        folder = Path(directory)
        write(folder / "intent.json", dict(seed=SEEDS[0]))
        execute(folder, mock=True)
        started = read(folder / "started.json")
        execute(folder, mock=True)
        assert read(folder / "started.json") == started and read(folder / "response.json")["status"] == "test_response"
        (folder / "response.json").unlink()
        execute(folder, mock=True)
        assert not (folder / "response.json").exists()
    with TemporaryDirectory(dir=campaign.output) as directory:
        probe = Campaign(Path(directory), plan, problem, campaign.env)
        folder = probe.output / "tasks" / f"{seed}/shared/001"
        folder.mkdir(parents=True)
        context = dict(initial[0], task_id=f"{seed}/shared/001", phase="formal_shared_initial")
        write(folder / "intent.json", dict(context, event="dispatch_intent", charged=False))
        execute(folder, mock=True)
        write(folder / "response.json", initial[0]["worker_result"])
        started = read(folder / "started.json")
        probe = Campaign(probe.output, plan, problem, campaign.env)
        probe.recover()
        recovered = probe.evaluate(seed, "shared", 1, context)
        assert recovered["feedback"]["outcome"] == "numerical_nonconvergence"
        assert read(folder / "started.json") == started
        assert len((probe.output / "calls.jsonl").read_text().splitlines()) == 3
    from threading import Barrier
    barrier = Barrier(plan["workers"])
    def occupy(_):
        with campaign.slot():
            barrier.wait(timeout=15)
    with ThreadPoolExecutor(max_workers=plan["workers"] + 1) as executor:
        list(executor.map(occupy, range(plan["workers"] * 2)))
    assert campaign.peak == plan["workers"]
    assert campaign.export(BUDGET, partial=True) is False
    assert len(read(campaign.output / "summary_partial.json")["results"]) == 30
    write(campaign.output / "preflight.json",
          dict(status="passed", true_rcaide_calls=0, arms=ARMS, seeds=SEEDS,
               call_anchors=[calls(end) for end in (32, 64, 320)], peak_test_compute=campaign.peak))
    print("Formal320 preflight passed | 5 arms | 192 screened shared candidates | 0 RCAIDE calls", flush=True)


def main():
    if sys.argv[1:2] == ["--physical-worker"]:
        execute(Path(sys.argv[2]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["formal320"], required=True)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--external-python", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--publish-on-completion", action="store_true")
    args = parser.parse_args()
    workspace = args.workspace = args.workspace.resolve()
    args.external_python = (args.external_python or workspace / "x57-baseline-py311/Scripts/python.exe").resolve()
    if args.resume and (args.output is None or args.prepare_only):
        parser.error("--resume requires --output and cannot be combined with --prepare-only")
    stamps = datetime.now(timezone(timedelta(hours=8)))
    stamp = stamps.strftime("%Y%m%d-%H%M%S")
    tag = "preflight" if args.prepare_only else "fresh"
    output = (args.output or workspace / "runs" / f"x57-formal320-{tag}-{stamp}").resolve()
    if args.resume:
        if not (output / "run_plan.json").is_file():
            parser.error("No frozen plan at --output")
    else:
        output.mkdir(parents=True, exist_ok=False)
    launcher = launcher_module()
    code = launcher.git(ROOT, "rev-parse", "HEAD").decode().strip()
    if not args.prepare_only and launcher.git(ROOT, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use committed code for the physical run")
    env = launcher.launch_environment(args.external_python, ROOT)
    os.environ.update(env)
    print(f"Formal320 {'resume' if args.resume else tag} | {code} | {output}", flush=True)
    with locked(workspace / ".x57-formal320.lock"), ExitStack() as stack:
        problem, prereg, environment, overlay = prepare(output, args, launcher)
        services = {arm: ExternalService(args.external_python, problem.base, problem.config_path,
                                         output, arm, stack, cold=True) for arm in COLD_EXTERNAL}
        identity = dict(schema="x57_five_methods_formal320_v1", batch_id=output.name, code_sha=code,
                        profile=args.profile, workers=args.workers, arms=list(ARMS), seeds=list(SEEDS),
                        checkpoint_positions=list(CHECKPOINTS), total_budget_per_arm=BUDGET, initial_count=INITIAL,
                        expected_calls=calls(BUDGET), history_reused=0, distance_nmi=47.5,
                        target_Wh=TARGET, terminal_energy_cap_Wh=CAP_WH, contract_id=problem.contract_id,
                        worker_overlay_sha256=overlay, worker_manifest_sha256=digest(problem.source_hashes),
                        config_sha256=sha256(problem.config_path), thread_settings=dict.fromkeys(THREADS, "1"),
                        environment=environment, external_environments={a: s.identity for a, s in services.items()},
                        random_search=RANDOM, mixed_variable_ga=GA, mean_switch_evaluation=33,
                        timeout_seconds=TIMEOUT, confirmation_exclusions=exclusions(prereg),
                        mode="preflight" if args.prepare_only else "physical")
        frozen = output / "run_plan.json"
        if args.resume:
            plan = read(frozen)
            if any(digest(plan[key]) != digest(value) for key, value in identity.items()):
                raise ValueError("Run plan identity changed. Resume with the original SHA, environment, and options")
        else:
            rosters = {}
            for seed in SEEDS:
                _, records, audit = points(problem, seed, set(identity["confirmation_exclusions"]), INITIAL)
                rosters[str(seed)] = dict(records=records, sampling=audit)
            plan = dict(identity, rosters=rosters, created_at_utc=utc_now(), prior_seed_audit=seed_audit(workspace))
            write(frozen, plan)
        campaign = Campaign(output, plan, problem, env)
        if args.prepare_only:
            preflight(campaign, services)
            return 0
        def stop(_signum, _frame):
            campaign.halt.set()
        for signum in (signal.SIGINT, signal.SIGBREAK):
            signal.signal(signum, stop)
        complete = campaign.run(services)
    if complete and args.publish_on_completion:
        from publish import publish
        print(f"Published Formal320: {publish(output)}", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
