"""R9 paired replay. Only ArchSBO N9..N64 is allowed to call physics, only with --run."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.x57_arch import external20 as x, kpls_watch as watch
from experiments.x57_arch.external20 import (run, base, core, digest, require, sha256, NODES,
                                              SEEDS, NEW, OLD, END, compact, peak, report_series)
from experiments.x57_arch.kpls_protocol import ARM, MAX_ASKS, components, fallback_seed

CODE = "9b79a77e51aace9ad2d10f7f32c87264796cfbbf"
FIVE = "f6f582362ca0001181a720e7e46dc86a7a7c3f71"
SHELF = "results/r9-external20-five-n64-9b79a77e51"
MANIFEST = "2c6ed08f72eab32d0304310852ba15a15bf1dae919eafc0aa37d7533254b2729"
ARMS = (*x.ARMS[:-1], ARM)
ENTRY = Path(__file__).with_name("archsbo_kpls.py")
WORKERS = 40


def calls(n):
    return len(SEEDS)*(n-8)


def archive(repository=ROOT):
    def read(name):
        return subprocess.check_output(["git", "-C", str(repository), "cat-file", "blob",
                                        f"{FIVE}:{SHELF}/{name}"])
    manifest = read("SHA256SUMS.txt")
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST, "Changed five-method manifest")
    hashes = {name: h for h, name in (line.split("  ", 1) for line in manifest.decode().splitlines())}

    def checked(name):
        data = read(name)
        require(hashlib.sha256(data).hexdigest() == hashes[name], "Changed archive: "+name)
        return data
    return checked


def make_plan(physical, case, code, exe, source):
    p, plan = x.make_plan(physical, case, code, WORKERS)
    require(source["code"] == CODE and tuple(source["arms"]) == x.ARMS, "Unexpected study")
    # contract includes interpreter version/path. Each run re-pins its own environment.
    local = {"physical", "external_python", "code", "workers", "contract"}
    for key in (set(source) | set(plan))-local:
        require(key in plan and key in source and digest(plan[key]) == digest(source[key]),
                "R9 reference mismatch: "+key)
    for key in ("waves", "sources"):
        plan.pop(key)
    plan.update(arms=[ARM], external_controls=[ARM], new_arms={str(s): [ARM] for s in SEEDS},
                external_python=str(exe.absolute()), reference_commit=FIVE, reference_manifest=MANIFEST,
                comparison_arms=ARMS, expected_calls=calls(END),
                calls_by_checkpoint={str(n): calls(n) for n in NODES},
                archsbo=dict(factory="get_arch_sbo_gp", init_size=8, kpls_n_dim=10,
                             effective_components="min(10, complete-1) when complete >= 2",
                             kernel="CONT_RELAX", surrogate_hierarchy=False, inner_domain="native",
                             rejection="first passing native ask, no tell or population reselection",
                             exhaustion="one paid screened random_search point with ordinary tell",
                             max_native_asks=MAX_ASKS, idle_seconds=watch.IDLE_SECONDS,
                             slot_seconds=watch.SLOT_SECONDS))
    return p, plan


def history(plan, read):
    tag = "case"+plan["case"]
    report = json.loads(read(tag+"/report.json"))
    require(report["case"] == tag and report["code"] == CODE and tuple(report["seeds"]) == SEEDS
            and tuple(report["arms"]) == ARMS[:-1], "Wrong cohort")
    initial, old = {}, {}
    for name, count in report["archive_shards"].items():
        with gzip.GzipFile(fileobj=io.BytesIO(read(tag+"/"+name))) as stream:
            size = 0
            for line in stream:
                obj = json.loads(line)
                row = obj["row"]
                s, a, i = row["seed"], row["arm"], row["evaluation"]
                require(s in SEEDS and obj["key"] == f"{tag}/{s}/{a}/{i:03d}", "Wrong slot")
                x.audit_row(plan, row, s, a, i)
                if a == "shared":
                    require(1 <= i <= 8 and (s, i) not in initial, "Repeated N8")
                    initial[s, i] = row
                else:
                    require(a in ARMS[:-1] and 9 <= i <= END and (s, a, i) not in old,
                            "Bad comparison slot")
                    old[s, a, i] = compact(row)
                size += 1
            require(size == count, "Truncated archive")
    require(len(initial) == 160 and len(old) == 5600, "Incomplete comparison archive")
    return {s: [initial[s, i] for i in range(1, 9)] for s in SEEDS}, old


def select_cores(topology):
    # One allowed logical CPU per physical core. Interleave sockets when possible.
    sockets = defaultdict(dict)
    for cpu, (socket, core_id) in sorted(topology.items()):
        sockets[socket].setdefault(core_id, cpu)
    result = []
    groups = [list(v.values()) for v in sockets.values()]
    for i in range(max(map(len, groups), default=0)):
        result.extend(g[i] for g in groups if i < len(g))
    require(len(result) >= WORKERS, f"Need 40 distinct physical cores, got {len(result)}")
    return result[:WORKERS]


def cpus():
    def topology(cpu):
        folder = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        return tuple(int((folder/key).read_text()) for key in ("physical_package_id", "core_id"))
    return select_cores({cpu: topology(cpu) for cpu in os.sched_getaffinity(0)})


@contextmanager
def pin_cpu(cpu):
    # Linux PID 0 applies to this calling thread. Both children inherit this CPU.
    before = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {cpu})
    try:
        require(os.sched_getaffinity(0) == {cpu}, "CPU affinity failed")
        yield
    finally:
        os.sched_setaffinity(0, before)


def audit_proposal(q, i, case=None, seed=None, key=None):
    valid = q["n_complete"]
    random = q["random_fallback"]
    require(q["charged_before"] == i-1 and 0 <= valid <= i-1
            and q["kpls_components"] == components(valid)
            and q["native_surrogate_trained"] == (valid >= 2)
            and q["from_native_population"] is False and type(random) is bool
            and 1 <= q["native_asks"] == len(q["precheck_rejections"])+int(not random) <= MAX_ASKS
            and all(r["duplicate"] or r["failed"] for r in q["precheck_rejections"]),
            "Unexpected proposal record")
    f = q["fallback"]
    if random:
        require(q["native_asks"] == MAX_ASKS and f["stream"] == fallback_seed(case, seed, i)
                and f["candidate_id"] == key and 0 <= f["screened_out"] and 0 <= f["duplicates"]
                and f["screened_out"] + f["duplicates"] < 10000, "Invalid fallback provenance")
    else:
        require(f is None, "Unexpected fallback data")


class Campaign(run.Campaign):
    def __init__(self, out, p, plan, read):
        out.mkdir(parents=True, exist_ok=True)
        super().__init__(out, plan, p, plan["external_python"], False)
        self.isolate = True
        self.comparison = self.out
        self.initial, self.old_results = history(plan, read)
        self.export_lock, self.exports = Lock(), {}
        core.pin(out/"plan.json", plan)
        require(self.done <= {f"{s}/{ARM}/{i:03d}" for s in SEEDS for i in range(9, END+1)},
                "Other study in this run directory")

    def message(self, s):
        return dict(self.options(s, ARM), protocol=x.r4.PROTOCOL,
                    initial=[x.arch_input(r) for r in self.initial[s]])

    def status(self, s, stage, **info):
        folder = self.out/"seeds"/str(s)
        folder.mkdir(parents=True, exist_ok=True)
        base.write(folder/"status.json", dict(stage=stage, time=base.now(), **info))
        return folder

    def preflight(self, s, cpu, end):
        with pin_cpu(cpu):
            folder = self.status(s, "checking_N8")
            msg = dict(self.options(s, ARM), probe=[(s, self.message(s)["initial"])])
            with watch.service(ENTRY, self.exe, folder/"probe.log", msg, None) as (report, _):
                require([item["seed"] for item in report["checks"]] == [s], "Missing N8 fit")
                core.pin(folder/"probe.json", report)
            self.status(s, "ready")
            print("READY", self.p.case, s, report, flush=True)

    def evaluate(self, s, arm, i, pick):
        require(arm == ARM and s in SEEDS and 9 <= i <= END and pick["phase"] == ARM,
                "Forbidden physical slot")
        key = self.p.space.key(self.p.candidate_class(**pick["candidate"]))
        audit_proposal(pick["proposal"], i, self.p.case, s, key)
        saved = self.tasks/str(s)/arm/f"{i:03d}"/"selection.json"
        if saved.exists():
            require(base.read(saved) == pick, "Non-deterministic optimizer replay: "+str(saved))
        return super().evaluate(s, arm, i, pick)

    def trajectory(self, s, cpu, end):
        self.preflight(s, cpu, end)
        log = self.out/f"{s}-{ARM}.log"
        folder = self.status(s, "starting")

        def progress(event):
            self.status(s, "rejected", **event)

        with pin_cpu(cpu), watch.service(ENTRY, self.exe, log, self.message(s), progress) as (ready, step):
            require(ready == dict(seed=s, ready=True), "Wrong optimizer")
            previous = None
            history = [compact(r) for r in self.initial[s]]
            fallbacks = 0
            for i in range(9, end+1):
                require(not self.stop.is_set(), "Campaign paused")
                self.status(s, "asking", evaluation=i)
                pick = step(dict(seed=s, previous=previous, ask=True, slot=i), i)
                q = pick["proposal"]
                fallbacks += int(q["random_fallback"])
                self.status(s, "evaluation", evaluation=i, asks=q["native_asks"],
                            random_fallback=q["random_fallback"])
                row = self.evaluate(s, ARM, i, pick)
                x.audit_row(self.plan, row, s, ARM, i)
                previous = x.arch_input(row)
                history.append(compact(row))
                if i in NODES:
                    summary = run.analysis.summary(self.p, history, s, ARM)[0]
                    core.pin(folder/f"n{i}.json", dict(summary, random_fallbacks=fallbacks))
                    self.checkpoint(i)
            step(dict(seed=s, previous=previous, ask=False, slot=end), end)
        self.status(s, "complete", evaluation=end, random_fallbacks=fallbacks)

    def checkpoint(self, n):
        # Each seed keeps moving. Only the last arrival writes the combined case tables.
        if n not in self.exports and all(x.settled(self, s, ARM, n) for s in SEEDS):
            with self.export_lock:
                if n not in self.exports:
                    self.exports[n] = export(self, n)


def export(c, n, source_for=None, *, source_at=None):
    """Revalidate receipts on disk. Only the new charged calls enter the gzip ledger."""
    seeds = SEEDS
    target = c.out/f"all20-n{n}"
    stats, raw, traces, bounds, events, audit = [], [], [], [], [], []
    with TemporaryDirectory(dir=c.out) as tmp:
        dest = Path(tmp)
        with gzip.GzipFile(str(dest/"calls.jsonl.gz"), "wb", mtime=0) as ledger:
            def paid(s, a, i):
                if source_at is not None:
                    folder, origin = source_at(s, i)
                else:
                    folder, origin = (c.out, c.plan) if source_for is None else source_for(s)
                row = run.verified(folder, c.p, origin, s, a, i)
                x.audit_row(c.plan, row, s, a, i)
                ledger.write((json.dumps(row, allow_nan=False, sort_keys=True)+"\n").encode())
                events.extend([(row["started_at_utc"], 1), (row["finished_at_utc"], -1)])
                if a == ARM:
                    q = row["proposal"]
                    audit_proposal(q, i, c.p.case, s, row["candidate_id"])
                    audit.append(dict(seed=s, evaluation=i, trained=q["native_surrogate_trained"],
                                      complete=q["n_complete"], k=q["kpls_components"],
                                      zero_constraints=",".join(q.get("zero_constraints", [])),
                                      random_fallback=q["random_fallback"],
                                      random_rejected=(q["fallback"] or {}).get("screened_out", 0),
                                      random_duplicates=(q["fallback"] or {}).get("duplicates", 0),
                                      refused=len(q["precheck_rejections"]), asks=q["native_asks"],
                                      from_population=q["from_native_population"], candidate_id=row["candidate_id"]))
                return compact(row)

            for s in seeds:
                shared = [compact(r) for r in c.initial[s]]
                for a in ARMS:
                    history = shared + [(paid(s, a, i) if a == ARM else c.old_results[s, a, i])
                                        for i in range(9, n+1)]
                    report_series(c, s, a, history, stats, raw, traces, bounds)
        require(len(events) == 2*calls(n) and len(audit) == len(seeds)*(n-8)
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
        report = dict(case=c.p.case, code=c.plan["code"], seeds=seeds, complete20=True,
                      checkpoint=n, arms=ARMS, new_calls=calls(n), peak=peak(events),
                      random_fallbacks=sum(int(r["random_fallback"]) for r in audit),
                      native_asks=sum(r["asks"] for r in audit),
                      historical_calls=len(seeds)*(8+5*(n-8)),
                      historical_source=FIVE, paired=tables["external_paired"],
                      independent=tables["external_paired_new"])
        require(0 < report["peak"] <= c.plan["workers"], "Unexpected concurrency")
        if "recovery" in c.plan:
            report["recovery"] = c.plan["recovery"]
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


def slots(campaigns, cores, end):
    require(len(cores) == len(set(cores)) == WORKERS and len(set(SEEDS)) == 20
            and [c.p.case for c in campaigns] == ["A", "B"], "Wrong paired design")
    return [(c, s, ARM, c.trajectory, (s, cores[j*20+i], end))
            for j, c in enumerate(campaigns) for i, s in enumerate(SEEDS)]


def execute(campaigns, root, end, cores=None):
    if cores is not None:
        jobs = slots(campaigns, cores, end)
        x.server.batch(campaigns, [job for job in jobs if not x.settled(job[0], job[1], ARM, end)], WORKERS)
    for c in campaigns:
        c.progress()
    for n in NODES:
        if n > end:
            break
        events = []
        for c in campaigns:
            c.checkpoint(n)
            if n in c.exports:
                events.extend(c.exports[n])
            else:
                c.partial_checkpoint(n)
        if len(events) == 4*calls(n):
            require(0 < peak(events) <= WORKERS, "Combined concurrency mismatch")
            core.pin(root/f"combined-n{n}.json", dict(seeds=SEEDS, checkpoint=n,
                     new_calls=2*calls(n), peak=peak(events), historical_source=FIVE))
    require(all(end in c.exports and not c.blocked for c in campaigns),
            "Incomplete campaign. Inspect isolated.json and logs before resuming.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=int, choices=NODES, default=END)
    parser.add_argument("--physical", type=Path, default=base.PHYSICAL)
    parser.add_argument("--runs", type=Path, default=core.HOME/"runs")
    parser.add_argument("--external-python", type=Path, default=core.EXE)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("--run", "--check", "--summarize"):
        mode.add_argument(flag, action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(dict(arm=ARM, cases=["A", "B"], seeds=SEEDS, workers=WORKERS, reuse_n8=320,
                          new_calls=2*calls(args.until), reference=FIVE, dispatch_cap_Wh=47000)), flush=True)
    if not (args.run or args.check or args.summarize):
        return
    code = base.git("rev-parse", "HEAD")
    require(not base.git("status", "--porcelain", "--untracked-files=no"), "Tracked changes")
    base.PHYSICAL = args.physical.resolve()
    os.environ["X57_R9_PHYSICAL"] = str(base.PHYSICAL)
    base.verify_base()
    root = args.runs.resolve()/("x57-r9-archsbo-kpls40-"+code[:10])
    root.mkdir(parents=True, exist_ok=True)
    with x.locked(root/"coordinator.lock"):
        cores = None if args.summarize else cpus()
        print("CPU", cores, "OUTPUT", root, flush=True)
        read = archive()
        campaigns = []
        for case in "AB":
            source = json.loads(read(f"plans/case{case}-formal-plan.json"))
            p, plan = make_plan(base.PHYSICAL, case, code, args.external_python, source)
            c = Campaign(root/f"case{case}", p, plan, read)
            campaigns.append(c)
        if args.check:
            jobs = [(c, s, a, c.preflight, params)
                    for c, s, a, _, params in slots(campaigns, cores, 8)]
            x.server.batch(campaigns, jobs, WORKERS)
            require(not any(c.blocked for c in campaigns), "Failed N8 fits. Inspect isolated.json")
            print("PREFLIGHT PASSED, no physical calls", flush=True)
            return
        if args.run:
            base.write(root/"affinity.json", {f"{c.p.case}/{s}": args_[1]
                       for c, s, _, _, args_ in slots(campaigns, cores, args.until)})
        execute(campaigns, root, args.until, cores)
        print("COMPLETE", root, flush=True)


if __name__ == "__main__":
    main()
