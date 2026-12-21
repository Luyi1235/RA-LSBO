"""R9 external comparisons only. No simulation without --run, no automatic upload."""
import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONHASHSEED"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.x57_arch import server_r9 as server, run, r4
from experiments.x57_arch.run import (base, core, digest, require, sha256, INITIAL, END,
                                      METHOD, EXTERNAL, NODES, SEEDS as OLD)
from experiments.x57_five_method_paper.durable import locked

NEW = (300007, 310019, 320009, 330017, 340007, 350003, 360007,
       370003, 380041, 390001, 400009, 410009, 420001, 430007)
SEEDS = OLD + NEW
ARCH = "archsbo_gp_screened"
ARMS = (METHOD, *EXTERNAL, ARCH)
WORKERS = 90
RESULTS = "27625f66eef2515ffb940103f5631e2fe28f33f1"
# Each entry pins both the plan and raw, unmodified N64 ledger (SHA-256).
SOURCES = {
    "A": ("case-a-ablation/caseA-n64",
          "e9292ac973a47a3fcd559729519f51b8c6c007e82891bc798109ba9075980b45",
          "3bb099ef5a1e25a04d066134c4f5db2d48f3ac643751e884ea34efe8032b48fa"),
    "B": ("case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64",
          "7dfe9ebd5a84e6a66d3ba44c05ac76086fe50150bc0c7d4c79fbdc12107e499d",
          "9324f122b492cd4be4d6e0853e983176db8cd3e0b0febc0dbf2a8637e76ce369"),
    "BX": ("case-b-external/caseB-n64",
           "d250dc5472ed9b82508db848be3cbd4e7970ab23b38c0d4feb578d59675ae71a",
           "526c98218163c43346177deca15d14ee3594f9b8c5ceb3ca451a747f96e79244"),
}


def active(seed):
    require(seed in SEEDS, "Unregistered seed")
    return (ARCH,) if seed in OLD else ARMS


def wave(k):
    return OLD[3*k:3*k+3] + NEW[7*k:7*k+7]


def calls(seeds, n):
    return sum((INITIAL if s in NEW else 0)+len(active(s))*(n-INITIAL) for s in seeds)


def estimate(workers, n):
    require(len(set(SEEDS)) == 20 and len(ARMS) == 6 and len(OLD) == 6, "Changed study")
    return dict(old=OLD, independent=NEW, methods=ARMS, cases=["A", "B"], workers=workers,
                waves=[wave(0), wave(1)], new_trajectories=2*sum(len(active(s)) for s in SEEDS),
                shared_initial_calls=2*len(NEW)*INITIAL, calls=2*calls(SEEDS, n),
                cumulative={str(i): 2*calls(SEEDS, i) for i in NODES if i <= n},
                total_budget=END, dispatch_cap_Wh=47000, qualification_calls=0)


def make_plan(physical, case, code, workers):
    p, plan = server.make_plan(physical, case, code, workers)
    for key in ("ablation", "a1", "method_labels", "shared_sha256", "reference_code"):
        plan.pop(key, None)
    sample = run.roster if case == "A" else r4.roster
    for index, seed in enumerate(NEW, len(OLD)):
        points = sample(p, seed, index)
        ids = {p.request(dict(candidate=x), code, seed, "shared", i)["candidate_id"]
               for i, x in enumerate(points, 1)}
        require(len(ids) == len(points) == INITIAL, "Invalid shared N8")
        plan["rosters"][str(seed)] = dict(points=points)
    starts = [p.space.key(p.candidate_class(**x)) for r in plan["rosters"].values()
              for x in r["points"]]
    require(len(set(starts)) == len(starts) == len(SEEDS)*INITIAL, "Duplicate or missing N8 designs")
    plan.update(stage="external", arms=ARMS, seeds=SEEDS, independent=NEW, development=OLD,
                external_controls=ARMS[1:], expected_calls=calls(SEEDS, END),
                calls_by_checkpoint={str(n): calls(SEEDS, n) for n in NODES},
                new_arms={str(s): active(s) for s in SEEDS}, reference_commit=RESULTS,
                sources=SOURCES, waves=[wave(0), wave(1)], archsbo=dict(
                    factory="get_arch_sbo_gp", init_size=8, kpls_n_dim=None,
                    inner_domain="common precheck; uniformly redraw inadmissible trials",
                    rejection="common gate, native selection among existing eligible infills, no rejected tell"))
    return p, plan


def materialize(root):
    """Read git objects as bytes, avoiding Windows newline or PowerShell recoding."""
    for name, h1, h2 in SOURCES.values():
        folder = root/name
        folder.mkdir(parents=True, exist_ok=True)
        for file, expected in (("plan.json", h1), ("calls.jsonl.gz", h2)):
            target = folder/file
            if not target.exists():
                temp = folder/(file+".partial")
                with temp.open("wb") as out:
                    subprocess.run(["git", "-C", str(ROOT), "cat-file", "blob",
                                    f"{RESULTS}:results/r9-final/{name}/{file}"], stdout=out, check=True)
                require(sha256(temp) == expected, "Unexpected archive bytes: "+file)
                temp.replace(target)
            require(sha256(target) == expected, "Reference mismatch: "+str(target))


def audit_plan(plan, source):
    for key in ("case", "schema_id", "config", "lsbo", "variables", "assumptions", "r9",
                "dispatch_cap_Wh", "initial", "total_budget", "direction", "units", "boundary",
                "performance_prior", "case_b_installation", "revision", "low_speed", "protocol", "study"):
        require(digest(plan.get(key)) == digest(source.get(key)), "Reference mismatch: "+key)
    require(tuple(source["seeds"]) == OLD and all(
        source["rosters"][str(s)] == plan["rosters"][str(s)] for s in OLD), "Different shared starts")


def audit_row(plan, row, s, a, i):
    require(row["call_id"] == f"{s}/{a}/{i:03d}" and row["charged"] is True
            and row["event"] == "settled" and row["dispatch_cap_Wh"] == 47000
            and (row["seed"], row["arm"], row["evaluation"]) == (s, a, i)
            and "replayed_from" not in row, "Unexpected observation")
    if a == "shared":
        require(row["candidate"] == plan["rosters"][str(s)]["points"][i-1], "Wrong shared point")
    f = row["feedback"]
    require((row["score"] is not None) == bool(f["completion"]) and
            f["outcome"] != "infrastructure_error", "Invalid terminal outcome")
    if plan["case"] == "B":
        raw = dict(row)
        del raw["reward"]
        require(r4.objective(raw) == row, "Invalid transport utility")
    else:
        loss = f["objective_Wh"]
        require(f["optimization_loss"] == loss and row["score"] == (None if loss is None else -loss),
                "Invalid stored energy")
    if a == ARCH:
        require(row["proposal"]["charged_before"] == i-1, "ArchSBO budget mismatch")


def compact(r):
    return {k: r[k] for k in ("evaluation", "feedback", "score", "candidate_id", "candidate",
                               "payload_kg", "kg_per_kWh")}


def historical(root, plan):
    """Separate shared optimizer inputs from reporting-only trajectories. Ignore all ablations."""
    shared, results = {}, {}
    for source in (["A"] if plan["case"] == "A" else ["B", "BX"]):
        name, _, _ = SOURCES[source]
        audit_plan(plan, base.read(root/name/"plan.json"))
        allowed = {"A": ("shared", *ARMS[:-1]), "B": ("shared", METHOD), "BX": EXTERNAL}[source]
        expected = {(s, a, i) for s in OLD for a in allowed
                    for i in (range(1, 9) if a == "shared" else range(9, 65))}
        with gzip.open(root/name/"calls.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                s, a, i = key = r["seed"], r["arm"], r["evaluation"]
                if a not in allowed:
                    continue
                require(key in expected, "Unexpected or repeated archive observation")
                expected.remove(key)
                audit_row(plan, r, s, a, i)
                if a == "shared":
                    shared[s, i] = r
                else:
                    results[key] = compact(r)
        require(not expected, "Missing archive calls")
    return {s: [shared[s, i] for i in range(1, 9)] for s in OLD}, results


def arch_input(row):
    """No solver artifacts, partial-energy history, sibling trajectories or acquisition metadata."""
    x = {k: row[k] for k in ("seed", "arm", "evaluation", "event", "charged",
                             "candidate_id", "candidate", "score")}
    f = row["feedback"]
    x["feedback"] = {k: f[k] for k in ("outcome", "completion", "optimization_loss",
                                        "objective_Wh", "constraint_kinds")}
    x["feedback"]["constraints"] = {k: v if f["constraint_kinds"][k] == "exact" else None
                                    for k, v in f["constraints"].items()}
    return x


class Campaign(run.Campaign):
    def __init__(self, out, p, plan, reference):
        out.mkdir(parents=True, exist_ok=True)
        super().__init__(out, plan, p, plan["external_python"], False)
        self.isolate = True
        self.comparison = self.out
        self.initial, self.old_results = historical(reference, plan)
        core.pin(out/"plan.json", plan)

    def options(self, s, a):
        return dict(super().options(s, a), protocol=r4.PROTOCOL)

    def check(self, a):
        if a != ARCH:
            return super().check(a)
        s = OLD[0]
        msg = dict(self.options(s, a), probe=self.plan["rosters"][str(s)]["points"])
        with run.service(Path(__file__).with_name("archsbo20.py"), self.exe,
                         self.out/"check-arch.log", msg) as receive:
            report = receive()
            require(report["checks"]["warm"]["native_surrogate_trained"] and
                    not report["checks"]["cold"]["native_surrogate_trained"], "GP startup probe failed")
            core.pin(self.out/"check-arch.json", report)

    def evaluate(self, s, arm, i, pick):
        require((s in NEW and arm == "shared" and 1 <= i <= 8) or
                (arm in active(s) and 9 <= i <= END), "Forbidden physical slot")
        return super().evaluate(s, arm, i, pick)

    def trajectory(self, s, a, end):
        if a != ARCH:
            return super().trajectory(s, a, end)
        key = (s, a)
        rows = self.histories.setdefault(key, list(self.initial[s]))
        if key not in self.live:
            msg = dict(self.options(s, a), initial=[arch_input(r) for r in rows])
            child = ExitStack()
            with self.guard:
                self.stack.callback(self.close_service, s, a, child)
            self.live[key] = child.enter_context(run.service(
                Path(__file__).with_name("archsbo20.py"), self.exe, self.out/f"{s}-{a}.log", msg))
        step = self.live[key]
        for i in range(len(rows)+1, end+1):
            require(not self.stop.is_set(), "Campaign paused")
            pick = step(s, arch_input(rows[-1]) if i > 9 else None)
            row = self.evaluate(s, a, i, pick)
            audit_row(self.plan, row, s, a, i)
            rows.append(row)
        if end == END:
            step(s, arch_input(rows[-1]), False)

def report_series(c, seed, arm, history, stats, raw, traces, bounds):
    n = len(history)
    require(len({r["candidate_id"] for r in history}) == n, "Repeated candidate")
    for k in NODES:
        if k <= n:
            summary, fields = run.analysis.summary(c.p, history[:k], seed, arm)
            stats.append(summary)
            bounds.extend(fields)
            if c.p.case == "B":
                raw.append(run.analysis.summary(c.p, r4.raw_view(history[:k]), seed, arm)[0])
    for i, row in enumerate(history, 1):
        top = run.analysis.best(history[:i])
        traces.append(dict(seed=seed, arm=arm, evaluation=i,
                           layout=row["candidate"]["discrete"]["prop_layout"],
                           outcome=row["feedback"]["outcome"],
                           best=abs(top["score"]) if top else None,
                           value=abs(row["score"]) if row["score"] is not None else None))


def peak(events):
    active = highest = 0
    for stamp, delta in sorted(events):
        active += delta
        highest = max(highest, active)
    require(active == 0, "Unmatched physical jobs")
    return highest


def export(c, n, seeds):
    """Revalidate receipts on disk. Only the new charged calls enter the gzip ledger."""
    combined = seeds == SEEDS
    target = c.out/(("all20" if combined else "wave1")+f"-n{n}")
    stats, raw, traces, bounds, events, audit = [], [], [], [], [], []
    with TemporaryDirectory(dir=c.out) as tmp:
        dest = Path(tmp)
        with gzip.GzipFile(str(dest/"calls.jsonl.gz"), "wb", mtime=0) as ledger:
            def paid(s, a, i):
                row = run.verified(c.out, c.p, c.plan, s, a, i)
                audit_row(c.plan, row, s, a, i)
                ledger.write((json.dumps(row, allow_nan=False, sort_keys=True)+"\n").encode())
                events.extend([(row["started_at_utc"], 1), (row["finished_at_utc"], -1)])
                if a == ARCH:
                    q = row["proposal"]
                    audit.append(dict(seed=s, evaluation=i, trained=q["native_surrogate_trained"],
                                      refused=len(q["precheck_rejections"]), asks=q["native_asks"],
                                      from_population=q["from_native_population"], candidate_id=row["candidate_id"]))
                return compact(row)

            for s in seeds:
                shared = ([paid(s, "shared", i) for i in range(1, 9)] if s in NEW else
                          [compact(r) for r in c.initial[s]])
                for a in ARMS:
                    history = shared + [(paid(s, a, i) if a in active(s) else c.old_results[s, a, i])
                                        for i in range(9, n+1)]
                    report_series(c, s, a, history, stats, raw, traces, bounds)
        require(len(events) == 2*calls(seeds, n) and len(audit) == len(seeds)*(n-8)
                and len(traces) == len(seeds)*len(ARMS)*n, "Incomplete checkpoint")
        tables = {"external_trajectories": traces, "boundary": bounds, "archsbo_audit": audit}
        for prefix, rows in (("external", stats), ("raw", raw)):
            if rows:
                tables[prefix+"_checkpoints"] = rows
                for suffix, cohort in (("", seeds), ("_new", NEW), ("_old", OLD)):
                    group = [r for r in rows if r["seed"] in cohort]
                    tables[prefix+"_paired"+suffix] = run.analysis.pairs(group, c.p.case)
        for name, rows in tables.items():
            if rows:
                run.table(dest/(name+".csv"), rows)
        report = dict(case=c.p.case, code=c.plan["code"], seeds=seeds, complete20=combined,
                      checkpoint=n, arms=ARMS, new_calls=calls(seeds, n), peak=peak(events),
                      historical_calls=len(set(seeds)&set(OLD))*(8+5*(n-8)),
                      historical_source=RESULTS, paired=tables["external_paired"],
                      independent=tables["external_paired_new"])
        require(0 < report["peak"] <= c.plan["workers"], "Unexpected concurrency")
        base.write(dest/"plan.json", c.plan)
        base.write(dest/"report.json", report)
        manifest = "".join(f"{sha256(f)}  {f.name}\n" for f in sorted(dest.iterdir()))
        (dest/"SHA256SUMS.txt").write_bytes(manifest.encode())
        if target.exists():
            require({p.name: sha256(p) for p in dest.iterdir()} ==
                    {p.name: sha256(p) for p in target.iterdir()}, "Changed checkpoint "+str(target))
        else:
            dest.rename(target)
    print("VERIFIED", target, report["new_calls"], flush=True)
    return events


def settled(c, s, a, n):
    return all(f"{s}/{a}/{i:03d}" in c.done for i in range(9, n+1))


def execute(campaigns, root, workers, until, summarize=False):
    for k in (0, 1):
        seeds = wave(k)
        print("WAVE", k+1, seeds, flush=True)
        if not summarize:
            server.batch(campaigns, [(c, s, "shared", c.init_point, (s, i))
                                     for c in campaigns for s in seeds if s in NEW
                                     for i in range(1, INITIAL+1)], workers)
        for c in campaigns:
            for s in seeds:
                if s in NEW:
                    c.independent(s, "shared", c.read_start, s)
        with ExitStack() as stack:
            for c in campaigns:
                c.stack = stack
            for n in NODES:
                if n > until:
                    break
                if not summarize:
                    jobs = [(c, s, a, c.trajectory, (s, a, n))
                            for c in campaigns for s in seeds for a in active(s)
                            if not settled(c, s, a, n)]
                    server.batch(campaigns, jobs, workers)
                events = []
                cohort = seeds if k == 0 else SEEDS
                for c in campaigns:
                    if c.blocked:
                        c.partial_checkpoint(n)
                        continue
                    require(all(settled(c, s, a, n) for s in cohort for a in active(s)),
                            f"Missing {c.p.case} N{n} settlements")
                    events.extend(export(c, n, cohort))
                if not any(c.blocked for c in campaigns):
                    require(peak(events) <= workers and len(events) == 4*calls(cohort, n),
                            "Combined budget or concurrency mismatch")
                    core.pin(root/f"wave{k+1}-n{n}.json", dict(seeds=cohort, peak=peak(events),
                             new_calls=len(events)//2, checkpoint=n, complete20=k == 1))
        for c in campaigns:
            c.histories.clear()
            c.live.clear()
            c.progress()
    require(not any(c.blocked for c in campaigns), "Inspect isolated.json before resuming")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, WORKERS+1), default=WORKERS, metavar="1..90")
    parser.add_argument("--until", type=int, choices=NODES, default=END)
    parser.add_argument("--physical", type=Path, default=base.PHYSICAL)
    parser.add_argument("--runs", type=Path, default=core.HOME/"runs")
    parser.add_argument("--external-python", type=Path, default=core.EXE)
    parser.add_argument("--reference", type=Path, help="Cache of the pinned results/r9-final subtree")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(estimate(args.workers, args.until), indent=2), flush=True)
    if not (args.run or args.check or args.summarize):
        return
    code = base.git("rev-parse", "HEAD")
    require(not base.git("status", "--porcelain", "--untracked-files=no"), "Tracked changes")
    base.PHYSICAL = args.physical.resolve()
    os.environ["X57_R9_PHYSICAL"] = str(base.PHYSICAL)
    base.verify_base()
    root = args.runs.resolve()/("x57-r9-external20-"+code[:10])
    reference = (args.reference or root/"reference").resolve()
    root.mkdir(parents=True, exist_ok=True)
    with locked(root/"coordinator.lock"):
        materialize(reference)
        campaigns = []
        for case in "AB":
            p, plan = make_plan(base.PHYSICAL, case, code, args.workers)
            plan["external_python"] = str(args.external_python.resolve())
            campaigns.append(Campaign(root/f"case{case}", p, plan, reference))
        if not args.summarize:
            require(args.external_python.is_file(), "Supply --external-python")
            for c in campaigns:
                c.jobs([(a, c.check, (a,)) for a in ARMS])
        if args.check:
            print("PREFLIGHT PASSED; no physical calls", flush=True)
            return
        execute(campaigns, root, args.workers, args.until, args.summarize)


if __name__ == "__main__":
    main()
