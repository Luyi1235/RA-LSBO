"""Verify and archive External20's five methods, excluding ArchSBO."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys

CODE = "9b79a77e51aace9ad2d10f7f32c87264796cfbbf"
HOME = Path("/mnt/sda/work/ra-lsbo-external20-9b79a77e51")
PHYSICAL = Path("/mnt/sda/work/ra-lsbo-r9-server/assets-8adc68bb/physical-base")
ROOT = HOME / "runs/x57-r9-external20-9b79a77e51"
FILES = ("selection.json", "request.json", "started.json", "response.json", "mass.json",
         "settled.json", "row.json", "battery_domain_trials.jsonl", "energy_audit.json")
METHODS = ("RA-LSBO", "logcei_screened_online", "scbo_screened_online",
           "mixed_variable_ga", "random_search")
KEY = "{}/{}/{}/{:03d}"


def read(path):
    return json.loads(path.read_bytes())


def dump(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n")


def sha(path):
    with path.open("rb") as f:
        return filehash(f)


def filehash(f):
    digest = sha256()
    for block in iter(lambda: f.read(1024**2), b""):
        digest.update(block)
    return digest.hexdigest()


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def shard(out, case, label, items, limit=220):
    """Keep Git blobs small while retaining each raw JSON receipt byte for byte."""
    info = {}
    stream = None
    try:
        for idx, r in enumerate(items):
            if idx % limit == 0:
                if stream:
                    stream.close()
                path = out / f"{case}-{label}-{idx//limit+1:03d}.jsonl.gz"
                stream = gzip.open(path, "xt", encoding="utf-8", compresslevel=3, newline="\n")
                info[path.name] = 0
            stream.write(dump(r) + "\n")
            info[path.name] += 1
    finally:
        if stream:
            stream.close()
    return info


def evidence(folder, names=FILES):
    return {n: (folder / n).read_bytes().decode("utf-8") for n in names if (folder / n).is_file()}


def timeout(x, p, plan, case, seed, arm, i, formal, store, isolation, binding=None):
    folder = formal / "tasks" / str(seed) / arm / f"{i:03d}"
    rel = KEY.format(case, seed, arm, i)
    saved, attempt = store / "original", store / "attempt-001"
    old, report = read(saved / "manifest.json"), read(attempt / "attempt-report.json")
    x.require(rel == report["slot"] and report["state"] == "verified"
              and old["source"] == str(folder) and old["isolation"] == isolation
              and isolation["error"] == "TimeoutExpired", "Missing verified original-point recovery " + rel)
    x.require(not any((folder / name).exists() for name in ("response.json", "mass.json", "row.json", "settled.json")),
              "Original timeout now has a formal settlement " + rel)
    for name in FILES[:3]:
        x.require(sha(folder / name) == sha(saved / name) == old["sha256"][name],
                  "Changed timeout evidence " + rel)
        if name != "started.json":
            x.require(sha(attempt / name) == sha(saved / name), "Changed original input " + rel)
    pick, task, start, raw, mass = [read(attempt / n) for n in FILES[:5]]
    response_sha = sha(attempt / "response.json")
    x.require(x.run.request_for(p, plan, seed, arm, i, pick) == task
              and x.digest(task) == start["request_hash"] == mass["request_hash"] == report["request_hash"]
              and read(folder / "started.json")["request_hash"] == x.digest(task)
              and task["candidate_id"] == report["candidate_id"]
              and mass["response_sha256"] == report["response_sha256"] == response_sha,
              "Unverified recovery identity " + rel)
    validator = x.run.validate(task, raw, mass, p.required_constraints,
                               x.run.expected(p.base, task)[task["design"]], isolate=True)
    validator.update(start=start["start"], finish=mass["finish"], pid=start["pid"])
    row = x.run.checked_record(plan, task, pick, validator, raw, attempt)
    row["response_sha256"] = response_sha
    x.audit_row(plan, row, seed, arm, i)
    x.require(x.digest(row) == report["row_digest"], "Recovered feedback changed " + rel)
    if binding:
        x.require((binding["candidate_id"], binding["request_hash"], binding["response_sha256"],
                   binding["row_digest"]) == (task["candidate_id"], x.digest(task), response_sha, x.digest(row)),
                  "Continuation uses another receipt " + rel)
    return dict(key=rel, source="server-exact-point-recovery", row=row, source_path=str(attempt),
                receipts=evidence(attempt, FILES+("attempt-report.json", "attempt-intent.json")),
                original_timeout=evidence(folder, FILES[:3]+("solver.log", "battery_domain_trials.jsonl")),
                original_timeout_manifest=old)


def regular(x, p, plan, source, case, seed, arm, i, origin):
    row = x.run.verified(source, p, plan, seed, arm, i)
    x.audit_row(plan, row, seed, arm, i)
    folder = source / "tasks" / str(seed) / arm / f"{i:03d}"
    return dict(key=KEY.format(case, seed, arm, i), source=origin, row=row, source_path=str(folder),
                receipts=evidence(folder))


def admissions(path):
    return {(q["case"], q["seed"], q["arm"]): q for q in read(path)["admitted"]}


def server(out, windows_admissions):
    sys.path.insert(0, str(HOME / "checkout"))
    from experiments.x57_arch import external20 as x
    x.require(x.base.git("rev-parse", "HEAD") == CODE
              and not x.base.git("status", "--porcelain", "--untracked-files=no"), "Wrong Linux checkout")
    x.base.PHYSICAL = PHYSICAL
    os.environ["X57_R9_PHYSICAL"] = str(PHYSICAL)
    x.base.verify_base()
    x.require(METHODS == x.ARMS[:-1], "Unexpected experiment methods")
    out.mkdir()
    linux = HOME / "continuation-linux-w10-v1"
    wkeys = {(q["case"], q["seed"], q["arm"]): q for q in windows_admissions}
    lkeys = admissions(linux / "admitted.json")
    x.require(not (wkeys.keys() & lkeys.keys()) and len(wkeys) == 13 and len(lkeys) == 10
              and read(linux / "run-status.json")["settled"] == 550, "Continuation cohort differs")
    index = {}
    for case in ("caseA", "caseB"):
        formal, resumed = ROOT / case, linux / case
        original = read(formal / "plan.json")
        physical, created = x.make_plan(PHYSICAL, case[-1], CODE, 90)
        created["external_python"] = original["external_python"]
        x.require(x.digest(created) == x.digest(original), "Changed Linux formal plan")
        restored = read(resumed / "plan.json")
        x.require({k for k in restored.keys() | original.keys()
                   if x.digest(restored.get(k)) != x.digest(original.get(k))} <= {"workers"},
                  "Linux continuation scientific plan differs")
        mixed_root = HOME / "continuation-two-isolated-v1/caseB"
        mixed_plan = read(mixed_root / "plan.json") if case == "caseB" else None
        iso = read(formal / "isolated.json")
        for name, data in (("formal-plan", original), ("continuation-plan", restored),
                           ("mixed-ga-server-plan", mixed_plan), ("original-isolations", iso)):
            if data is not None:
                write(out / f"{case}-{name}.json", data)
        counts, gaps = Counter(), []

        def stream():
            for s in x.NEW:
                for a in ("shared", *METHODS):
                    key = (case, s, a)
                    parent = formal / "tasks" / str(s) / a
                    cutoff = 19 if key == ("caseB", 370003, "mixed_variable_ga") else 9
                    for i in (range(1, 9) if a == "shared" else range(9, 65)):
                        rel = KEY.format(case, s, a, i)
                        orig = parent / f"{i:03d}"
                        if (orig / "row.json").exists():
                            x.require(not ((key in wkeys or key in lkeys) and i >= 9)
                                      and not (cutoff == 19 and i >= 19), "Competing formal claim " + rel)
                            r = regular(x, physical, original, formal, case, s, a, i, "server-formal")
                        else:
                            x.require(a != "shared" and f"{s}/{a}" in iso, "Missing unisolated slot " + rel)
                            if i == cutoff:
                                store = (HOME / ("caseb-370003-mixedga-n19-recovery-v1/recovery/slots"
                                         if cutoff == 19 else "recovery-exact-v1/slots") / rel)
                                binding = wkeys.get(key) or lkeys.get(key)
                                if cutoff == 19:
                                    x.require(x.digest(original) == x.digest(mixed_plan), "MixedGA plan changed")
                                r = timeout(x, physical, original, case, s, a, i, formal, store,
                                            iso[f"{s}/{a}"], binding)
                            else:
                                x.require(not any((orig/n).exists() for n in ("started.json","mass.json","response.json")),
                                          "Conflicting formal physical claim " + rel)
                                if key in lkeys:
                                    r = regular(x, physical, restored, resumed, case, s, a, i, "server-continuation")
                                elif cutoff == 19 and 20 <= i <= 27:
                                    r = regular(x, physical, mixed_plan, mixed_root, case, s, a, i, "server-mixedga-continuation")
                                else:
                                    x.require((key in wkeys and i >= 10) or (cutoff == 19 and i >= 28),
                                              "Unexpected unresolved five-method slot " + rel)
                                    x.require(not (mixed_root / "tasks" / str(s) / a / f"{i:03d}" / "started.json").exists()
                                              if cutoff == 19 else True, "Conflicting MixedGA continuation claim")
                                    gaps.append(rel)
                                    continue
                        counts[r["source"]] += 1
                        yield r
        files = shard(out, case, "server", stream())
        index[case] = dict(files=files, counts=dict(counts), windows_expected=gaps)
        print(case, index[case]["counts"], "Windows keys", len(gaps), flush=True)
    write(out / "server-index.json", index)
    print("SERVER_READ_ONLY_EXPORT_VERIFIED", flush=True)


def verify_zip(path, sidecar):
    from zipfile import ZipFile
    if sha(path) != read(sidecar)["sha256"]:
        raise ValueError("Invalid ZIP digest: " + str(path))
    with ZipFile(path) as z:
        manifest = json.loads(z.read("SHA256.json"))
        for n, want in manifest.items():
            with z.open(n) as entry:
                if filehash(entry) != want:
                    raise ValueError(f"Invalid archived entry {path}: {n}")
    return manifest


def merge(server_path, out):
    import local_continuation as local
    x = local.x
    x.require(x.base.git("rev-parse","HEAD") == CODE
              and not x.base.git("status","--porcelain","--untracked-files=no"), "Wrong Windows checkout")
    x.base.PHYSICAL = local.PHYSICAL
    os.environ["X57_R9_PHYSICAL"] = str(local.PHYSICAL)
    x.base.verify_base()
    x.materialize(local.HERE / "reference")
    origw = local.OUT
    sp = read(server_path/"server-index.json")
    moved = local.WORK / "runs/x57-external20-workstation-handoff-mixedga-v1"
    z1 = origw/"verified-checkpoints/checkpoint-n64.zip"
    z2 = moved/"checkpoint-n64.zip"
    manifests = {origw: verify_zip(z1,z1.with_suffix(".sha256.json")),
                 moved: verify_zip(z2,z2.with_suffix(".sha256.json"))}
    wkeys = admissions(origw/"admitted.json")
    x.require(len(wkeys) == 13 and read(moved/"status.json")["settled"] == 64, "Incomplete Windows batches")
    out.mkdir()
    shutil.copy2(__file__,out/"archive_external20_five.py")
    plans = out/"plans"
    plans.mkdir()
    shutil.copy2(server_path/"server-index.json",plans/"server-index.json")
    for f in server_path.glob("case?-*.json"):
        shutil.copy2(f,plans/f.name)
    for f in ("input/manifest.json","input/linux-handoff.json","probe.json","snapshot-hash.json"):
        shutil.copy2(moved/f, plans/("mixedga-windows-"+Path(f).name))
    shutil.copy2(origw/"admitted.json",plans/"windows-w12-admitted.json")
    write(plans/"windows-archive-sha256.json",{"w12":sha(z1),"mixedga":sha(z2)})
    counts_total, seen_total = Counter(), 0
    for case in ("caseA","caseB"):
        c = out / case
        c.mkdir()
        formal = read(server_path/f"{case}-formal-plan.json")
        p, fresh = x.make_plan(local.PHYSICAL,case[-1],CODE,90)
        x.require({k for k in fresh.keys()|formal.keys()
                   if x.digest(fresh.get(k))!=x.digest(formal.get(k))} <= {"physical","contract","external_python"},
                  "Changed cross-platform scientific plan")
        rows, counts, sources = {}, Counter(), {}
        seen_claims = set()

        def admit(r):
            key = r["key"]
            cas,s,a,i = key.split("/")
            t = int(s),a,int(i)
            x.require(cas == case and t not in rows, "Conflicting or repeated observation "+key)
            row = r["row"]
            x.audit_row(formal,row,*t)
            if "receipts" in r:
                data=r["receipts"]
                ret=sha256(data["response.json"].encode()).hexdigest()
                rq=x.digest(json.loads(data["request.json"]))
                x.require(ret==row["response_sha256"]==json.loads(data["mass.json"])["response_sha256"]
                          and rq==json.loads(data["mass.json"])["request_hash"]==json.loads(data["started.json"])["request_hash"],
                          "Raw evidence checksum mismatch "+key)
                x.require((key,rq,ret) not in seen_claims,"Repeated physical claim")
                seen_claims.add((key,rq,ret))
            rows[t]=x.compact(row)
            sources[t]=r["source"]
            counts[r["source"]]+=1
            return r

        for name,want in sp[case]["files"].items():
            path=server_path/name
            n=0
            for row in records(path):
                admit(row)
                n+=1
            x.require(n==want,"Server shard is incomplete")
            shutil.copy2(path,c/path.name)

        def history():
            source_kinds = ("A",) if case=="caseA" else ("B","BX")
            for kind in source_kinds:
                path, plan_sha, calls_sha=x.SOURCES[kind]
                shelf=local.HERE/"reference"/path
                x.require(sha(shelf/"plan.json")==plan_sha and sha(shelf/"calls.jsonl.gz")==calls_sha,
                          "Historical source changed")
                x.audit_plan(formal,read(shelf/"plan.json"))
                want = {"A": {"shared",*METHODS}, "B":{"shared",x.METHOD}, "BX":set(METHODS)-{x.METHOD}}[kind]
                shutil.copy2(shelf/"plan.json",plans/f"{case}-historical-{kind}-plan.json")
                for r in records(shelf/"calls.jsonl.gz"):
                    s,a,i=r["seed"],r["arm"],r["evaluation"]
                    if a not in want:
                        continue
                    x.require(s in x.OLD and i in (range(1,9) if a=="shared" else range(9,65)),
                              "Unexpected historical slot")
                    yield admit(dict(key=KEY.format(case,s,a,i),source="historical-"+kind,row=r,
                                     source_commit=x.RESULTS,source_archive=path,source_archive_sha256=calls_sha))
        catalog=shard(c,case,"historical",history())
        native={}
        for cohort in ((origw,) if case=="caseA" else (origw,moved)):
            wplan = read(cohort/case/"plan.json") if cohort==origw else read(cohort/"plan.json")
            workers=12 if cohort==origw else 1
            wproblem, local_fresh=x.make_plan(local.PHYSICAL,case[-1],CODE,workers)
            local_fresh["external_python"]=wplan["external_python"]
            x.require(x.digest(wplan)==x.digest(local_fresh), "Changed Windows native plan")
            shutil.copy2(cohort/case/"plan.json" if cohort==origw else cohort/"plan.json",
                         plans/f"{case}-windows-{workers}-plan.json")
            native[cohort]=(wproblem,wplan)

        def windows():
            for key in sp[case]["windows_expected"]:
                _, s, a, i=key.split("/")
                s,i=int(s),int(i)
                cohort=moved if (s,a)==(370003,"mixed_variable_ga") else origw
                wsrc=moved if cohort==moved else origw/case
                wproblem,wplan=native[cohort]
                if cohort==origw:
                    x.require(i>=10 and (case,s,a) in wkeys, "Unassigned Windows slot "+key)
                    bind=wkeys[case,s,a]
                    baseline=origw/case/"imported"/str(s)/a/"n9.json"
                    path=f"{case}/imported/{s}/{a}/n9.json"
                    x.require(sha(baseline)==manifests[cohort][path]
                              and x.digest(read(baseline)["row"])==bind["row_digest"]
                              and rows[s,a,9]==x.compact(read(baseline)["row"]),
                              "Windows feedback does not bind to the verified Linux retry")
                else:
                    manifest=read(moved/"input/manifest.json")
                    x.require(case=="caseB" and i>=28 and manifest["last"]==27
                              and manifest["linux_dispatch_disabled"], "Invalid MixedGA handoff")
                    if i==28:
                        for j in range(20,28):
                            r=read(moved/f"input/tasks/370003/mixed_variable_ga/{j:03d}/row.json")
                            x.require(rows[s,a,j]==x.compact(r),f"MixedGA handoff disagrees at N{j}")
                folder=wsrc/"tasks"/str(s)/a/f"{i:03d}"
                for filename in FILES[:7]:
                    x.require(sha(folder/filename)==manifests[cohort][(folder/filename).relative_to(cohort).as_posix()],
                              "Windows raw receipt differs from sealed archive "+key)
                t=regular(x,wproblem,wplan,wsrc,case,s,a,i,
                          "workstation-mixedga-continuation" if cohort==moved else "workstation-continuation")
                yield admit(t)
        catalog.update(shard(c,case,"workstation",windows()))
        expected={(s,a,i) for s in x.SEEDS for a in ("shared",*METHODS)
                  for i in (range(1,9) if a=="shared" else range(9,65))}
        x.require(rows.keys()==expected, f"Wrong merged coverage {case}: missing={expected-rows.keys()}")
        x.require(len(rows)==5760,"Expected 5,760 unique observations per case")
        stats, raw, traces, bounds = [], [], [], []
        class Wrapper:
            pass
        ctx=Wrapper()
        ctx.p=p
        for s in x.SEEDS:
            for a in METHODS:
                seq=[rows[s,"shared",i] for i in range(1,9)]+[rows[s,a,i] for i in range(9,65)]
                x.report_series(ctx,s,a,seq,stats,raw,traces,bounds)
        for t in traces:
            t["source"]=sources[t["seed"],"shared" if t["evaluation"]<=8 else t["arm"],t["evaluation"]]
        for name,data in (("external_checkpoints",stats),("raw_checkpoints",raw),
                          ("external_trajectories",traces),("boundary",bounds)):
            if data:
                x.run.table(c/(name+".csv"),data)
        for prefix,data in (("external",stats),("raw",raw)):
            for label,seeds in (("",x.SEEDS),("_new",x.NEW),("_old",x.OLD)):
                pairs=x.run.analysis.pairs([r for r in data if r["seed"] in seeds],p.case)
                if pairs:
                    x.run.table(c/(f"{prefix}_paired{label}.csv"),pairs)
        write(c/"report.json",dict(case=case,code=CODE,history_commit=x.RESULTS,checkpoints=x.NODES,
                 seeds=x.SEEDS,development=x.OLD,independent=x.NEW,arms=METHODS,n64_trajectories=100,
                 observations=len(rows),historical=1728,new_unique=4032,counts_by_source=counts,
                 archive_shards={**sp[case]["files"],**catalog},
                 outcomes=Counter(r["feedback"]["outcome"] for r in rows.values())))
        counts_total.update(counts)
        seen_total+=len(rows)
        print("MERGED",case,dict(counts),flush=True)
    write(out/"report.json",dict(code=CODE,history_commit=x.RESULTS,cases=["caseA","caseB"],arms=METHODS,
          check_points=x.NODES,seeds=x.SEEDS,observations=seen_total,n64_trajectories=200,
          new_unique=8064,historical=3456,counts_by_source=counts_total,archsbo_included=False,
          generated_utc=datetime.now(timezone.utc).isoformat(),new_calls_during_archive=0))
    (out/"README.md").write_text(
        "# External20: five-method N64 archive\n\n"
        "Both cases include all 20 seeds and all five non-ArchSBO methods. Six development seeds and "
        "14 independent seeds are reported separately and together. Case A minimizes stored energy (Wh). "
        "The primary Case B comparison uses the frozen R9 transport utility; the raw Case B view reports "
        "payload per stored energy (kg/kWh) before the bounded powered-lift credit.\n\n"
        "The per-call shards store each shared initialization once, with complete row data and source "
        "provenance. New observations include preserved request, start, mass and response bytes. Historical "
        "rows cite the fixed source commit and compressed ledger checksum. Recovery shards also preserve "
        "the original timeout attempt. No started task was redispatched for this archive. "
        "The formal server ledger was read only. `external_trajectories.csv` expands shared observations "
        "across methods for analysis; do not sum those rows to count physical evaluations.\n\n"
        "See each case's `external_paired.csv`, `external_paired_old.csv`, `external_paired_new.csv` and "
        "`external_checkpoints.csv` for N16/N32/N48/N64 comparisons.\n",encoding="utf-8")
    files={q.relative_to(out).as_posix():sha(q) for q in sorted(out.rglob("*")) if q.is_file()}
    (out/"SHA256SUMS.txt").write_text("".join(f"{v}  {n}\n" for n,v in files.items()),encoding="utf-8")
    print("VERIFIED_EXTERNAL20_FIVE_N64",seen_total,flush=True)


if __name__ == "__main__":
    from base64 import b64decode
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("server","merge"))
    parser.add_argument("source")
    parser.add_argument("out",type=Path)
    arg=parser.parse_args()
    if arg.mode=="server":
        server(arg.out,json.loads(b64decode(arg.source)))
    else:
        merge(Path(arg.source),arg.out)
