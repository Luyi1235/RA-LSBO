"""Paired R9 studies. Default is a plan only. No Git writes or automatic uploads."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.x57_arch import run, r4
from experiments.x57_arch.policies import COMPLETE
from experiments.x57_arch.run import (ARMS, END, EXTERNAL, INITIAL, METHOD, NODES, SEEDS,
                                      base, core, digest, require, sha256)
from experiments.x57_five_method_paper.durable import locked

WORKERS = 72
SOURCE = "8900f7b4ee3c0dff81d46bdee262d1901bfed329"
REFERENCE = f"x57-arch-b-ablation-{SOURCE[:10]}-r9"
N8_SHA = "68205e548c99cb95f33d57691cc4cf996b285ec37fb20fbce2fdb2d75c42e747"
ABLATION = (METHOD, COMPLETE, *ARMS[2:])
CASES = {"all": "AB", "case1": "A", "case2": "B"}


def arms(case):
    return (*ABLATION, *EXTERNAL) if case == "A" else EXTERNAL


def calls(case, n):
    shared = INITIAL if case == "A" else 0
    return len(SEEDS) * (shared + len(arms(case)) * (n - INITIAL))


def estimate(cases, workers, until):
    trajectories = len(SEEDS) * sum(len(arms(k)) for k in cases)
    return dict(seeds=SEEDS, arms={k: arms(k) for k in cases}, trajectories=trajectories,
                workers=workers, parallel_trajectories=min(workers, trajectories),
                threads_per_job=1, until=until, optimization_calls=sum(calls(k, until) for k in cases),
                qualification_calls=12 if "A" in cases else 0, dispatch_cap_Wh=47000)


def make_plan(physical, case, code, workers):
    p = run.Problem(physical, "unused", case, revision=run.R3 if case == "B" else None)
    r4.enable(p, r9=True)
    plan = run.plan_for(p, code, "ablation" if case == "A" else "external", workers)
    plan.update(server_r9=True, arms=arms(case), expected_calls=calls(case, END),
                calls_by_checkpoint={str(n): calls(case, n) for n in NODES},
                external_controls=EXTERNAL, external_reference=METHOD)
    if case == "A":
        plan.update(r9=r4.R9, boundary=r4.BOUNDARY, search=r4.SEARCH_RULE,
                    dispatch_cap_Wh=p.dispatch_cap_Wh, performance_prior=r4.R9["performance_prior"],
                    method_labels=dict(zip(ABLATION, (METHOD, "A1", "A2", "A3"))),
                    ablation=ABLATION, a1="terminal observations only, all calls charged and excluded")
    else:
        require(r4.valid_study(plan), "Invalid Case 2 R9 study")
        plan.update(reference_code=SOURCE, shared_sha256=N8_SHA)
    return p, plan


def read_archive(root, n, plan):
    """Only the published B N8 enters an optimizer. Later rows are for reporting."""
    folder = root / f"{REFERENCE}-n{n}"
    sums = {}
    for line in (folder / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        checksum, filename = line.split(maxsplit=1)
        require(filename not in sums, "Duplicate archive checksum")
        sums[filename] = checksum
    for name in ("plan.json", "report.json", "calls.jsonl.gz"):
        require(sha256(folder / name) == sums[name], "Corrupt reference " + name)
    if n == INITIAL:
        require(sums["calls.jsonl.gz"] == N8_SHA, "Wrong shared archive")
    source, report = [base.read(folder / f"{key}.json") for key in ("plan", "report")]
    require(source["code"] == report["code"] == SOURCE and source["stage"] == report["stage"] == "ablation"
            and tuple(source["arms"]) == ARMS and report["checkpoint"] == n and report["case"] == "B"
            and report["replayed_calls"] == 0, "Wrong Case 2 reference")
    for key in ("case", "revision", "protocol", "study", "r9", "boundary", "dispatch_cap_Wh",
                "battery_cap_Wh", "low_speed", "case_b_installation", "search", "rosters",
                "config", "variables", "seeds", "initial", "total_budget", "units", "direction",
                "schema_id", "lsbo", "performance_prior", "assumptions"):
        require(digest(source[key]) == digest(plan[key]), "Reference mismatch: " + key)
    expected = {(s, a, i) for s in SEEDS for a in ("shared", *ARMS)
                for i in (range(1, INITIAL+1) if a == "shared" else range(INITIAL+1, n+1))}
    require(report["new_calls"] == report["evaluations"] == len(expected), "Reference count mismatch")
    result = {}
    with gzip.open(folder / "calls.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            s, a, i = key = row["seed"], row["arm"], row["evaluation"]
            require(key in expected and row["charged"] is True and row["event"] == "settled"
                    and row["call_id"] == f"{s}/{a}/{i:03d}" and row["dispatch_cap_Wh"] == 47000,
                    "Unexpected or duplicate Case 2 observation")
            expected.remove(key)
            if a == "shared":
                require(row["candidate"] == plan["rosters"][str(s)]["points"][i-1], "Changed shared point")
            if a in ("shared", METHOD):
                raw = dict(row)
                del raw["reward"]
                require(r4.objective(raw) == row, "Wrong reference utility")
                result[key] = row
    require(not expected, "Incomplete reference")
    return result


class Campaign(run.Campaign):
    def __init__(self, out, plan, p, exe, reference):
        out.mkdir(parents=True, exist_ok=True)
        super().__init__(out, plan, p, exe, False)
        self.isolate = True
        self.reference = reference
        self.comparison = reference if p.case == "B" else out
        self.baseline = {}
        if p.case == "B":
            self.baseline = read_archive(reference, INITIAL, plan)
        core.pin(out / "plan.json", plan)

    def options(self, s, a):
        # Invoke the common R9 policy code without enabling Case B hardware or utility in A.
        return dict(super().options(s, a), protocol=r4.PROTOCOL)

    def read_start(self, s):
        if self.p.case == "B":
            self.initial[s] = [self.baseline[s, "shared", i] for i in range(1, INITIAL+1)]
        else:
            super().read_start(s)

    def read_paid(self, root, s, arm, n):
        if self.p.case == "B" and arm == METHOD:
            return [self.baseline[s, arm, i] for i in range(INITIAL+1, n+1)]
        return super().read_paid(root, s, arm, n)

    def export(self, n):
        if self.p.case == "B":
            path = self.reference / f"{REFERENCE}-n{n}" / "SHA256SUMS.txt"
            if not path.exists():
                # Keep settled calls and export external-only results separately.
                # A later --summarize will pair without launching workers.
                stats = []
                for s in SEEDS:
                    for a in self.arms:
                        paid = self.read_paid(self.out, s, a, n)
                        history = self.initial[s] + paid
                        require(len(set(r["candidate_id"] for r in history)) == n, "Repeated design")
                        stats.append(run.analysis.summary(self.p, history, s, a)[0])
                run.table(self.out / f"external-only-n{n}.csv", stats)
                print(f"Case 2 N{n} external complete. Pairing awaits {path}", flush=True)
                return
            reference = read_archive(self.reference, n, self.plan)
            require(all(reference[k] == v for k, v in self.baseline.items()), "Reference prefix changed")
            self.baseline = reference
        super().export(n)

    def save(self, n, report, rows, files):
        require(len(rows) == calls(self.p.case, n), "Unexpected charged count")
        report.update(r9=r4.R9, external_controls=EXTERNAL, a1=self.plan.get("a1"))
        if self.p.case == "B":
            report["ra_lsbo_source"] = f"{REFERENCE}-n{n}"
            report["reference_sha256"] = sha256(self.reference / report["ra_lsbo_source"] / "calls.jsonl.gz")
        groups = {"external": EXTERNAL}
        if self.p.case == "A":
            groups["ablation"] = ABLATION[1:]
        for name, controls in groups.items():
            files[name + "_paired.csv"] = [r for r in report["paired"] if r["control"] in controls]
            for table in ("checkpoints.csv", "trajectories.csv"):
                files[name + "_" + table] = [r for r in files[table] if r["arm"] in (METHOD, *controls)]
        super().save(n, report, rows, files)
        folder = self.out / f"{self.out.name}-n{n}"
        names = sorted(["plan.json", "report.json", "calls.jsonl.gz", *files])
        (folder / "SHA256SUMS.txt").write_text(
            "".join(f"{sha256(folder / k)}  {k}\n" for k in names), encoding="utf-8")


def batch(campaigns, jobs, workers):
    """One shared pool, including both cases. A trajectory never has two in-flight asks."""
    def execute(c, s, a, fn, args):
        label = f"{s}/{a}/{args[-1]}"
        with c.guard:
            c.active.add(label)
        try:
            c.independent(s, a, fn, *args)
        finally:
            with c.guard:
                c.active.discard(label)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(execute, *job) for job in jobs}
        try:
            while pending:
                done, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for item in done:
                    item.result()
                if not done:
                    for c in campaigns:
                        c.progress()
        except BaseException:
            for c in campaigns:
                c.stop.set()
            for job in pending:
                job.cancel()
            raise
    for c in campaigns:
        c.progress()


def settled(c, n):
    return all(f"{s}/{a}/{i:03d}" in c.done for s in SEEDS for a in c.arms
               for i in range(INITIAL+1, n+1))


def execute(campaigns, workers, until, summarize=False):
    if not summarize:
        batch(campaigns, [(c, s, "shared", c.init_point, (s, i))
                          for c in campaigns if c.p.case == "A" for s in SEEDS
                          for i in range(1, INITIAL+1)], workers)
    for c in campaigns:
        for s in SEEDS:
            c.independent(s, "shared", c.read_start, s)
    with ExitStack() as stack:
        for c in campaigns:
            c.stack = stack
        for n in NODES:
            if n > until:
                break
            if not summarize:
                batch(campaigns, [(c, s, a, c.trajectory, (s, a, n))
                                  for c in campaigns if not settled(c, n)
                                  for s in SEEDS for a in c.arms], workers)
            for c in campaigns:
                if c.blocked:
                    c.partial_checkpoint(n)
                    continue
                require(settled(c, n), f"Missing settlements for {c.p.case} N{n}")
                c.export(n)
    for c in campaigns:
        c.progress()
    require(not any(c.blocked for c in campaigns), "Review isolated.json before resuming")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=CASES, default="all")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--until", type=int, choices=NODES, default=END)
    parser.add_argument("--physical", type=Path, default=base.PHYSICAL)
    parser.add_argument("--runs", type=Path, default=core.HOME / "runs")
    parser.add_argument("--reference", type=Path, help="Directory containing the original Case B R9 -n* archives")
    parser.add_argument("--external-python", type=Path, default=core.EXE if core.EXE.is_file() else Path(sys.executable))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify inputs and synthetic optimizer probes only")
    mode.add_argument("--run", action="store_true", help="Authorize physical qualification and optimization")
    mode.add_argument("--summarize", action="store_true", help="Verify and pair existing calls only")
    args = parser.parse_args(argv)
    require(1 <= args.workers <= WORKERS, "Expected 1 to 72 workers")
    cases = CASES[args.study]
    print(json.dumps(estimate(cases, args.workers, args.until), indent=2), flush=True)
    if not (args.run or args.check or args.summarize):
        return
    code = base.git("rev-parse", "HEAD")
    require(not base.git("status", "--porcelain", "--untracked-files=no"), "Tracked changes")
    base.PHYSICAL = args.physical.resolve()
    os.environ["X57_R9_PHYSICAL"] = str(base.PHYSICAL)
    base.verify_base()
    runs = args.runs.resolve()
    reference = (args.reference or runs / REFERENCE).resolve()
    root = runs / f"x57-r9-comparison-{code[:10]}"
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / "coordinator.lock"):
        campaigns = []
        for case in cases:
            p, plan = make_plan(base.PHYSICAL, case, code, args.workers)
            plan["external_python"] = str(args.external_python.resolve())
            campaigns.append(Campaign(root / f"case{case}", plan, p, plan["external_python"], reference))
        if not args.summarize:
            # Check one independent service per case and arm before any flight.
            for c in campaigns:
                c.jobs([(a, c.check, (a,)) for a in c.arms])
        if args.check:
            return
        if "A" in cases and args.run:
            out = root / "caseA-qualify"
            out.mkdir(exist_ok=True)
            p = run.Problem(base.PHYSICAL, "unused", "A")
            plan = run.plan_for(p, code, "qualify", min(12, args.workers))
            core.pin(out / "plan.json", plan)
            run.Campaign(out, plan, p, None, False).qualify()
        execute(campaigns, args.workers, args.until, args.summarize)


if __name__ == "__main__":
    main()
