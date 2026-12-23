"""R9 paired augmentation: exactly two cases x fourteen additional seeds x three controls."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.x57_arch import archsbo40 as z, external20 as x
from experiments.x57_arch.archsbo40 import (base, core, run, require, digest, sha256,
                                            NEW, OLD, SEEDS, NODES, END)

WORKERS = 84
METHOD = run.METHOD
ARMS = {"A": x.server.ABLATION[1:], "B": run.ARMS[1:]}
JOBS = tuple((case, s, a) for case in "AB" for s in NEW for a in ARMS[case])


def calls(n):
    return 3*len(NEW)*(n-8)  # one case


def make_plan(physical, case, code, source):
    p, plan = z.make_plan(physical, case, code, Path(sys.executable), source)
    for k in ("archsbo", "external_python", "external_controls", "external_reference"):
        plan.pop(k, None)
    arms = ARMS[case]
    plan.update(stage="ablation", arms=arms, ablation=(METHOD, *arms),
                method_labels=dict(zip(arms, ("A1","A2","A3"))), a1=arms[0],
                new_arms={str(s): arms for s in NEW}, seeds=NEW, development=OLD,
                comparison_arms=(METHOD, *arms), workers=WORKERS, case_workers=42,
                optimizer_python=sys.executable, expected_calls=calls(END),
                calls_by_checkpoint={str(n): calls(n) for n in NODES},
                reused_shared=8*len(NEW), reused_method=METHOD)
    require(plan["initial"] == 8 and plan["total_budget"] == 64 and plan["dispatch_cap_Wh"] == 47000
            and (case == "A" or x.r4.valid_study(plan)), "R9 protocol drift")
    return p, plan


def label(case, seed, arm):
    return f"{case}/{seed}/{arm}"


def normalized(v):
    return re.sub(r"[^a-z0-9]", "", v.lower())


def read_affinity(path):
    mapping = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = {normalized(k): k for k in reader.fieldnames or []}
        def column(*names):
            for name in names:
                if name in headers:
                    return headers[name]
            raise ValueError("Need case,seed,arm,cpu columns (cpu is the Linux logical CPU ID)")
        cc = column("case", "casename", "caseid")
        sc = column("seed", "seedid")
        ac = column("arm", "method", "algorithm", "ablation", "variant", "group", "control")
        pc = column("logicalcpu", "logicalcpuid", "cpu", "cpuid", "linuxcpu", "processor", "logicalprocessor")
        for row in reader:
            case = normalized(row[cc]).replace("case", "").upper()
            require(case in ARMS, "Expected Case A or Case B")
            seed = int(row[sc])
            aliases = {normalized(a): a for a in ARMS[case]}
            aliases.update({f"a{i}": a for i,a in enumerate(ARMS[case],1)})
            arm = aliases.get(normalized(row[ac]))
            key = label(case, seed, arm)
            require(arm and seed in NEW and key not in mapping, "Unexpected or repeated job: "+key)
            mapping[key] = int(row[pc])
    require(set(mapping) == {label(*j) for j in JOBS} and len(mapping) == WORKERS,
            "Incomplete affinity CSV. Expected 84 jobs.")
    return mapping


def core_id(cpu):
    folder = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return tuple(int((folder/k).read_text()) for k in ("physical_package_id","core_id"))


def check_cores(mapping, reserved):
    require(set(reserved) == {f"{case}/{s}" for case in "AB" for s in SEEDS},
            "Wrong ArchSBO affinity map")
    allowed = os.sched_getaffinity(0)
    require(set(mapping.values()) <= allowed, "CPU outside allowed affinity")
    used = {core_id(cpu) for cpu in mapping.values()}
    protected = {core_id(cpu) for cpu in reserved.values()}
    require(len(used) == WORKERS and len(protected) == 40 and not used.intersection(protected),
            "Repeated physical core or overlap with ArchSBO (including SMT siblings)")


def audit(arm, q, i, trained):
    if arm == x.server.COMPLETE:
        require(q["training_rows"] == trained and q["charged_before"] == i-1, "A1 training count")
        if not trained:
            require(q["variant"] == arm, "Unexpected cold A1")
            return
    a = q["risk_audit"]
    require(a["variant"] == arm and q["r9"] == x.r4.R9 and q["boundary"] == x.r4.BOUNDARY
            and not q["performance_gp_use_learned_mean"] and not a["prior_names"]
            and a["branch_only"] == (arm == "local_risk")
            and a["completion_off"] == (arm == "no_risk_head"), "Incorrect R9 variant")
    if arm in (ARMS["A"][0], ARMS["B"][0]):
        fit = q["engineering_energy_fit"]
        require(fit["complete_only"] and not fit["n_prefix"], "Partial energies in A1")


class Campaign(run.Campaign):
    def __init__(self, out, p, plan, read):
        out.mkdir(parents=True, exist_ok=True)
        super().__init__(out, plan, p, sys.executable, False)
        self.isolate = True
        self.initial, records = z.history(plan, read)
        self.references = {k:v for k,v in records.items() if k[1] == METHOD}
        del records
        self.export_lock, self.exports = Lock(), set()
        core.pin(out/"plan.json", plan)
        allowed = {f"{s}/{a}/{i:03d}" for s in NEW for a in self.arms for i in range(9, END+1)}
        require(self.done <= allowed, "Unexpected physical receipts")

    def evaluate(self, s, arm, i, pick):
        require(s in NEW and arm in ARMS[self.p.case] and 9 <= i <= END, "Forbidden physical call")
        return super().evaluate(s, arm, i, pick)

    def trajectory(self, s, arm, cpu, end):
        require((self.p.case, s, arm) in JOBS and end in NODES, "Unexpected job")
        # Never fill a gap ahead of existing physical claims. A started task
        # is settled only by the original durable worker protocol.
        parent = self.tasks/str(s)/arm
        folders = sorted(d for d in parent.glob("*") if d.is_dir())
        for i, folder in enumerate(folders,9):
            require(i<=END and folder.name==f"{i:03d}", "Non-contiguous task history")
            if not (folder/"row.json").exists():
                require(folder==folders[-1], "Unsettled task before later observations")
                if not (folder/"started.json").exists():
                    require(all(f.name in ("selection.json","request.json") for f in folder.iterdir()),
                            "Ambiguous worker claim. Inspect "+str(folder))
        initial = self.initial[s]
        seen = {r["candidate_id"] for r in initial}
        require(len(seen) == 8, "Invalid shared N8")
        trained = sum(bool(r["feedback"]["completion"]) for r in initial)
        print("TRAJECTORY", self.p.case, s, arm, "CPU", cpu, "until", end, flush=True)
        msg = dict(self.options(s,arm), protocol=x.r4.PROTOCOL, initial=initial)
        log = self.out/f"{s}-{arm}.log"
        previous = None
        with z.pin_cpu(cpu), run.service(run.ENTRY, sys.executable, log, msg) as step:
            for i in range(9, end+1):
                require(not self.stop.is_set(), "Campaign paused")
                pick = step(s, previous)
                audit(arm, pick["proposal"], i, trained)
                task = run.request_for(self.p, self.plan, s, arm, i, pick)
                require(task["candidate_id"] not in seen, "Duplicate design before dispatch")
                row = self.evaluate(s, arm, i, pick)
                x.audit_row(self.plan, row, s, arm, i)
                audit(arm, row["proposal"], i, trained)
                require(row["candidate_id"] == task["candidate_id"], "Replay mismatch")
                seen.add(row["candidate_id"])
                trained += int(row["feedback"]["completion"])
                previous = row
                if i in NODES:
                    self.checkpoint(i)
            step(s, previous, False)

    def checkpoint(self, n):
        if n not in self.exports and all(x.settled(self,s,a,n) for s in NEW for a in self.arms):
            with self.export_lock:
                if n not in self.exports:
                    export(self,n)
                    self.exports.add(n)


def slots(campaigns, mapping, n):
    require(len(campaigns)==2 and [c.p.case for c in campaigns]==["A","B"], "Wrong campaigns")
    return [(c,s,a,c.trajectory,(s,a,mapping[label(c.p.case,s,a)],n))
            for c in campaigns for s in NEW for a in c.arms if not x.settled(c,s,a,n)]


def old_controls(c, repository):
    """Reporting only. Check both original shared rows and the full matching R9 reference."""
    tag = c.p.case
    path, h1, h2 = x.SOURCES[tag]
    def read(file, checksum):
        data = subprocess.check_output(["git","-C",str(repository),"cat-file","blob",
                                        f"{x.RESULTS}:results/r9-final/{path}/{file}"])
        require(hashlib.sha256(data).hexdigest()==checksum, "Changed six-seed archive")
        return data
    reference = json.loads(read("plan.json",h1))
    x.audit_plan(c.plan, reference)
    expected = {(s,a,i) for s in OLD for a in ("shared",METHOD,*c.arms)
                for i in (range(1,9) if a=="shared" else range(9,END+1))}
    old = {}
    with gzip.GzipFile(fileobj=io.BytesIO(read("calls.jsonl.gz",h2))) as stream:
        for line in stream:
            r=json.loads(line)
            s,a,i=key=r["seed"],r["arm"],r["evaluation"]
            if a not in ("shared",METHOD,*c.arms):
                continue
            require(key in expected, "Duplicate or unexpected historical evaluation")
            expected.remove(key)
            x.audit_row(c.plan,r,s,a,i)
            if a=="shared":
                require(x.compact(r)==x.compact(c.initial[s][i-1]), "Different N8")
            elif a==METHOD:
                require(x.compact(r)==c.references[key], "Different R9 reference")
            else:
                old[key]=x.compact(r)
    require(not expected, "Missing historical controls")
    return old


def export(c, n, old=None):
    """Every receipt is re-validated. Only newly paid calls enter the compressed ledger."""
    seeds = NEW if old is None else SEEDS
    target = c.out/(("new14" if old is None else "all20")+f"-n{n}")
    stats, raw, traces, bounds, events = [], [], [], [], []
    with TemporaryDirectory(dir=c.out) as tmp:
        dest = Path(tmp)
        with gzip.GzipFile(str(dest/"calls.jsonl.gz"), "wb", mtime=0) as ledger:
            for s in seeds:
                prefix = [x.compact(r) for r in c.initial[s]]
                for arm in (METHOD, *c.arms):
                    history = list(prefix)
                    trained = sum(bool(r["feedback"]["completion"]) for r in prefix)
                    for i in range(9,n+1):
                        if arm == METHOD:
                            r = c.references[s,arm,i]
                        elif s in OLD:
                            r = old[s,arm,i]
                        else:
                            row = run.verified(c.out,c.p,c.plan,s,arm,i)
                            x.audit_row(c.plan,row,s,arm,i)
                            audit(arm,row["proposal"],i,trained)
                            ledger.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
                            events.extend([(row["started_at_utc"],1),(row["finished_at_utc"],-1)])
                            r = x.compact(row)
                        trained += int(r["feedback"]["completion"])
                        history.append(r)
                    x.report_series(c,s,arm,history,stats,raw,traces,bounds)
        require(len(events)==2*calls(n) and len(traces)==len(seeds)*4*n, "Incomplete checkpoint")
        tables = {"trajectories":traces,"boundary":bounds}
        for prefix,rows in (("",stats),("raw_",raw)):
            if rows:
                tables[prefix+"checkpoints"]=rows
                tables[prefix+"paired"]=run.analysis.pairs(rows,c.p.case)
                if old is not None:
                    for key,group in (("new",NEW),("old",OLD)):
                        tables[prefix+"paired_"+key]=run.analysis.pairs(
                            [r for r in rows if r["seed"] in group],c.p.case)
        for name,rows in tables.items():
            if rows:
                run.table(dest/(name+".csv"),rows)
        report = dict(case=c.p.case, code=c.plan["code"], checkpoint=n, seeds=seeds,
                      arms=(METHOD,*c.arms), a1=c.arms[0], new_calls=calls(n), peak=x.peak(events),
                      reference=z.FIVE, original_six=x.RESULTS if old is not None else None,
                      paired=tables["paired"], ledger="new control evaluations only")
        require(0<report["peak"]<=42, "Unexpected concurrency")
        base.write(dest/"plan.json",c.plan)
        base.write(dest/"report.json",report)
        manifest = "".join(f"{sha256(f)}  {f.name}\n" for f in sorted(dest.iterdir()))
        (dest/"SHA256SUMS.txt").write_bytes(manifest.encode())
        if target.exists():
            require({p.name:sha256(p) for p in dest.iterdir()} ==
                    {p.name:sha256(p) for p in target.iterdir()}, "Changed checkpoint "+str(target))
        else:
            dest.rename(target)
    print("VERIFIED",target,report["new_calls"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("plan","check","run","summarize","merge"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--until",type=int,choices=NODES,default=END)
    parser.add_argument("--affinity",type=Path)
    parser.add_argument("--reserved",type=Path)
    parser.add_argument("--physical",type=Path)
    parser.add_argument("--runs",type=Path)
    parser.add_argument("--repository",type=Path)
    parser.add_argument("--six-repository",type=Path)
    args=parser.parse_args()
    require(len(set(JOBS))==WORKERS and not set(OLD).intersection(NEW),"Wrong cohort")
    print(json.dumps(dict(arms=ARMS,seeds=NEW,workers=WORKERS,per_case=42,threads=1,
                          reference=z.FIVE,initial=8,until=args.until,
                          new_calls=2*calls(args.until),dispatch_cap_Wh=47000)),flush=True)
    if args.plan:
        return
    code=base.git("rev-parse","HEAD")
    require(not base.git("status","--porcelain","--untracked-files=no"),"Tracked changes")
    base.PHYSICAL=args.physical.resolve()
    os.environ["X57_R9_PHYSICAL"]=str(base.PHYSICAL)
    base.verify_base()
    root=args.runs.resolve()/"x57-r9-ablation14-w84"
    root.mkdir(parents=True,exist_ok=True)
    with x.locked(root/"coordinator.lock"):
        if args.check or args.run:
            from importlib.metadata import version
            print("Optimizer dependencies", {name:version(name) for name in
                  ("torch","gpytorch","botorch","scipy","numpy","scikit-learn")},flush=True)
            mapping=read_affinity(args.affinity)
            check_cores(mapping,base.read(args.reserved))
            print("84 distinct cores, no ArchSBO overlap",flush=True)
        read=z.archive(args.repository)
        campaigns=[]
        for case in "AB":
            source=json.loads(read(f"plans/case{case}-formal-plan.json"))
            p,plan=make_plan(base.PHYSICAL,case,code,source)
            campaigns.append(Campaign(root/f"case{case}",p,plan,read))
        if args.check:
            print("CHECK PASSED: plans, archive, roster and CPU affinity. No solver calls.",flush=True)
            return
        if args.run:
            core.pin(root/"affinity.json",mapping)
            jobs=slots(campaigns,mapping,args.until)
            print("DISPATCH",len(jobs),"jobs in one pool",flush=True)
            x.server.batch(campaigns,jobs,WORKERS)
        for c in campaigns:
            for n in NODES:
                if n<=args.until:
                    c.checkpoint(n)
        require(all(not c.blocked and args.until in c.exports for c in campaigns),
                "Incomplete. Check progress.json and isolated.json for each case.")
        if args.merge:
            for c in campaigns:
                old=old_controls(c,args.six_repository)
                for n in NODES:
                    if n<=args.until:
                        export(c,n,old)
        print("COMPLETE",root,flush=True)


if __name__=="__main__":
    main()
