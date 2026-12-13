"""12 single-thread processes, fixed historical candidate sets, no RCAIDE solver."""
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import gzip
import json
import multiprocessing
import shutil
import subprocess
from tempfile import TemporaryDirectory
import uuid

from experiments.x57_case_c_payload.run import git, write, read
from experiments.x57_lookahead.replay import (SOURCE, INIT, FROZEN, HERE, SEEDS, rows, MultiRisk,
                                              X57LiveProblem, torch)
from experiments.x57_lookahead.paired import evaluate, summary
from ra_lsbo.x57_residual import screened, fit_margin, DryStall, STALL

PREFIXES = (16, 32, 48)
HISTORIES = ("residual", "direct")


def prepare(out):
    for ref in (SOURCE, INIT):
        sha = ref.split(":")[0]
        try:
            git("cat-file", "-e", sha+"^{commit}")
        except subprocess.CalledProcessError:
            git("fetch", "--no-tags", "origin", sha)
    for s in SEEDS:
        initial = [r for r in rows(INIT, s) if r["arm"] == "shared"][:8]
        online = rows(SOURCE, s)
        data = {a: list(map(screened, initial+[r for r in online if r["arm"] == a])) for a in HISTORIES}
        for items in data.values():
            if ([r["evaluation"] for r in items]!=list(range(1,65)) or
                    not all(r["seed"] == s and r["charged"] and r["backend"]=="rcaide" for r in items)):
                raise ValueError(f"Bad source {s}")
        # Only compact observations go to temporary per-seed inputs.
        for items in data.values():
            for r in items:
                r["proposal"] = {"score": r["proposal"].get("score")}
                for key in ("precheck", "response_sha256"):
                    r.pop(key, None)
        with gzip.open(out/f"{s}.gz","wt",encoding="utf-8",compresslevel=1) as f:
            json.dump(data, f, allow_nan=False)


def load(out, seed):
    with gzip.open(out/f"{seed}.gz","rt",encoding="utf-8") as f:
        return json.load(f)


def experiment(out, seed, history, base):
    p = X57LiveProblem(base, HERE.parent/"x57_case_c_payload/config.json", out/"unused")
    from lsbo.surrogate import Surrogate
    prefix = load(out, seed)[history]
    donors = {}
    for donor in SEEDS:
        if seed == donor:
            continue
        other = load(out, donor)
        roster = {}
        for arm in HISTORIES:
            for r in other[arm][8:]:
                key = r["candidate_id"]
                if key != p.space.key(p.candidate_class(**r["candidate"])):
                    raise ValueError("Candidate identity mismatch")
                if key in roster and roster[key]["feedback"] != r["feedback"]:
                    raise ValueError("Repeated candidate returned inconsistent feedback")
                roster[key] = r
        donors[donor] = roster

    checks, records = [], []
    with TemporaryDirectory(dir=out) as td:
        a = MultiRisk(p,seed,prefix[:8],Path(td)/"native",history,set())
        opt = a.optimizer
        rep = opt.representation
        for r in prefix[8:max(PREFIXES)+1]:
            k = r["evaluation"]-1
            if k%8 == 0:
                rep.fit(opt.observations, 60 if k==8 else 20)
                opt.last_representation_update = k
            if k in PREFIXES:
                incumbent = min(q["feedback"]["objective_Wh"] for q in prefix[:k] if q["feedback"]["usable"])
                def fixed(phase, refine_surrogate):
                    raw = Surrogate(opt.observations,rep,opt.problem.required_constraints,seed+k,45,k<32,
                                    analytical_constraints=opt.problem.analytical_constraints)
                    model = refine_surrogate(raw,rep)
                    point = p.candidate_class(**r["candidate"])
                    err = abs(float(model.score(rep.features([point]))[0])-r["proposal"]["score"])
                    if err > 1.e-4 or not err >= 0 or a.energy_fallback:
                        raise ValueError(f"Source replay mismatch {seed}/{history}/{k}: {err}")
                    checks.append(err)
                    for name, prior in (("residual",DryStall(p.space)), ("direct",lambda x: torch.zeros_like(x[...,0]))):
                        fitted = model.native.native
                        pair = fit_margin(opt,rep,(fitted.offset,fitted.scale),STALL,prior)
                        if pair is None:
                            raise ValueError("Missing stall observations")
                        fitted.constraints = dict(fitted.constraints, stall_speed=pair)
                        for donor, pool in donors.items():
                            held = {cid: obs for cid,obs in pool.items() if cid not in opt.seen}
                            record = evaluate(model,rep,p,held,seed,history,k,donor,incumbent)
                            records.append(dict(record, risk_model=name))
                    return point, {}
                opt.propose = fixed
                opt.settings.use_prior = k<32
                a.ask()
            a.pending = r["candidate_id"], r["phase"]
            a.tell(dict(r,arm=a.arm))
    if len(records)!=len(PREFIXES)*10:
        raise ValueError("Incomplete diagnostic")
    return dict(seed=seed, history=history, errors=checks, records=records)


def job(out, seed, history, base):
    with (out/f"{seed}-{history}.log").open("w",encoding="utf-8") as stream, redirect_stdout(stream):
        return experiment(out,seed,history,base)


def summarize(batch):
    rec = [r for b in batch for r in b["records"]]
    report = dict(status="complete", new_rcaide_calls=0, source=SOURCE, shared=INIT,
                  maximum_score_error=max(x for b in batch for x in b["errors"]), splits=len(batch),
                  matched_settings=len(rec)//2, methods={})
    for arm in HISTORIES:
        z = [r for r in rec if r["risk_model"]==arm]
        report["methods"][arm] = dict(overall=summary(z), by_prefix={str(k):summary(
            [r for r in z if r["prefix"]==k]) for k in PREFIXES},
            by_seed={str(s):summary([r for r in z if r["seed"]==s]) for s in SEEDS})
    return report


def publish(out, code):
    branch = "refs/heads/results/"+out.name
    receipt = out/"commit.json"
    if not receipt.exists():
        env = dict(os.environ,GIT_INDEX_FILE=str(out/("idx-"+uuid.uuid4().hex)))
        git("read-tree",code,env=env)
        for name in ("report.json","plan.json","decisions.jsonl.gz"):
            blob = git("hash-object","-w","--stdin",data=(out/name).read_bytes())
            git("update-index","--add","--cacheinfo","100644",blob,"results/"+out.name+"/"+name,env=env)
        tree = git("write-tree",env=env)
        write(receipt,dict(sha=git("commit-tree",tree,"-p",code,"-m","Archive "+out.name)))
    sha = read(receipt)["sha"]
    git("push","origin",sha+":"+branch)
    if git("ls-remote","origin",branch).split()[0]!=sha:
        raise RuntimeError("Published SHA mismatch")
    print("PUBLISHED",branch,sha,flush=True)


def threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=range(1,13),default=12)
    parser.add_argument("--workspace",type=Path,default=Path("D:/RA-LSBO"))
    parser.add_argument("--no-push",action="store_true")
    args = parser.parse_args()
    code = git("rev-parse","HEAD")
    if git("status","--porcelain","--untracked-files=no"):
        raise ValueError("Use a clean fixed checkout")
    if not os.getenv("GIT_EXE"):
        os.environ["GIT_EXE"] = shutil.which("git") or "C:/Program Files/Git/cmd/git.exe"
    out = (args.workspace/"runs"/("x57-lookahead-"+code[:10])).resolve()
    out.mkdir(parents=True,exist_ok=True)
    base = FROZEN
    print("OFFLINE ONLY",code,out,flush=True)
    tasks = [(s,h) for s in SEEDS for h in HISTORIES]
    if not (out/"report.json").exists():
        prepare(out)
        write(out/"plan.json",dict(code=code,source=SOURCE,shared=INIT,prefixes=PREFIXES,
                                    workers=args.workers,seed_history=tasks,new_calls=0))
        files = {(s,h):out/f"{s}-{h}.json" for s,h in tasks}
        done = sum(f.exists() for f in files.values())
        with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn"),
                                 initializer=threads) as pool:
            jobs = [pool.submit(job,out,s,h,base) for s,h in tasks if not files[s,h].exists()]
            for future in as_completed(jobs):
                item = future.result()
                write(files[item["seed"],item["history"]], item)
                done += 1
                print(f"VERIFIED {done}/12 seed={item['seed']} arm={item['history']}",flush=True)
        batch = [read(files[t]) for t in tasks]
        with gzip.open(out/"decisions.jsonl.gz","wt",encoding="utf-8",compresslevel=1) as f:
            for item in batch:
                for r in item["records"]:
                    f.write(json.dumps(r,allow_nan=False)+"\n")
        report = summarize(batch)
        if report["matched_settings"]!=180:
            raise ValueError("Missing paired cases")
        write(out/"report.json",report)
    print("VERIFIED_X57_LOOKAHEAD",read(out/"report.json")["matched_settings"],"RCAIDE=0",flush=True)
    if not args.no_push:
        publish(out,code)


if __name__=="__main__":
    main()
