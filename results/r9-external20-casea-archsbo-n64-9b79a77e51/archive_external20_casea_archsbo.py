"""Archive validated Case A ArchSBO receipts and pair with the pinned five methods."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import archive_external20_five as common

CODE, CASE = common.CODE, "caseA"
ARM = "archsbo_gp_screened"
FIVE = "f6f582362ca0001181a720e7e46dc86a7a7c3f71"
FIVE_PATH = "results/r9-external20-five-n64-9b79a77e51/caseA"
BRANCH = "r9-external20-casea-archsbo-n64-9b79a77e51"
H = common.HOME
read, write, sha = common.read, common.write, common.sha


def plan_matches(x, a, b, permitted=()):
    diff = {k for k in a.keys() | b.keys() if x.digest(a.get(k)) != x.digest(b.get(k))}
    x.require(diff <= set(permitted), "Changed scientific plan: " + repr(diff))


def server(out):
    sys.path.insert(0, str(H/"continuation-two-isolated-v1"))
    import continue_external20_two_isolated as prior
    rec, x = prior.rec, prior.x
    x.require(x.base.git("rev-parse", "HEAD") == CODE and not
              x.base.git("status", "--porcelain", "--untracked-files=no"), "Changed checkout")
    x.base.PHYSICAL = common.PHYSICAL
    os.environ["X57_R9_PHYSICAL"] = str(common.PHYSICAL)
    x.base.verify_base()
    p, fresh = x.make_plan(common.PHYSICAL, "A", CODE, 90)
    formal = common.ROOT/CASE
    plan = read(formal/"plan.json")
    plan_matches(x, fresh, plan, ("external_python",))
    isolation = read(formal/"isolated.json")
    linux = H/"continuation-linux-w10-v1"
    linux_plan = read(linux/CASE/"plan.json")
    plan_matches(x, plan, linux_plan, ("workers",))
    linux_binding = common.admissions(linux/"admitted.json")[CASE,310019,ARM]
    moved = {350003:(24, prior.HERE/CASE), 370003:(41, H/"archsbo-370003-continuation-v1")}
    out.mkdir()
    write(out/"formal-plan.json", plan)
    write(out/"linux-plan.json", linux_plan)
    write(out/"isolations.json", {k:v for k,v in isolation.items() if k.endswith("/"+ARM)})
    write(out/"linux-admission.json", linux_binding)
    for s,(cut,root) in moved.items():
        plan_matches(x, plan, read(root/"plan.json"))
        x.require(read(root/"status.json")["settled"] == 64, f"Incomplete {s}")
        path = root/"checkpoint-n64.zip"
        common.verify_zip(path, path.with_suffix(".sha256.json"))
        shutil.copyfile(path, out/f"continuation-{s}-n64.zip")
        shutil.copyfile(path.with_suffix(".sha256.json"), out/f"continuation-{s}-n64.sha256.json")

    def power(s, i, root, source):
        diagnostic = (prior.HERE/"casea-diagnostic" if s == 350003
                      else root/"evidence/diagnostic-attempt")
        admission = read(root/"admitted.json")
        task = read(source/"request.json")
        rq = x.digest(task)
        x.require(admission["request_hash"] == rq and admission["replayed_through"] == i,
                  "Power admission identity differs")
        with gzip.open(diagnostic/"power-samples.json.gz", "rt", encoding="utf-8") as f:
            samples = json.load(f)
        violations = prior.raw_violations(samples["segments"])
        power_data = read(diagnostic/"power-violations.json")
        x.require(violations and violations == power_data["violations"] and
                  samples["request_hash"] == power_data["request_hash"] == rq and
                  all((source/n).read_bytes() == (diagnostic/n).read_bytes() for n in prior.NAMES[:2]),
                  "Power diagnostic differs")
        other = prior.checked(p, plan, s, ARM, i, diagnostic, violations=violations)
        row = prior.checked(p, plan, s, ARM, i, source, violations=violations)
        x.require(x.digest(row) == admission["row_digest"] and row["score"] is None
                  and row["feedback"] == other["feedback"], "Changed power rejection")
        return dict(key=common.KEY.format(CASE,s,ARM,i), source="server-validated-power-rejection",
                    row=row, receipts=common.evidence(source), source_path=str(source),
                    diagnostic=dict(bundle=f"continuation-{s}-n64.zip", request_hash=rq,
                                    violations=violations))

    gaps = []
    def stream():
        for s in x.SEEDS:
            for i in range(9,65):
                slot = formal/"tasks"/str(s)/ARM/f"{i:03d}"
                if (slot/"row.json").exists():
                    if s in moved:
                        x.require(i < moved[s][0], "Conflicting formal row")
                    x.require(s not in (155921,310019), "Conflicting formal timeout row")
                    yield common.regular(x,p,plan,formal,CASE,s,ARM,i,"server-formal")
                elif s in (155921,310019) and i == 9:
                    key = common.KEY.format(CASE,s,ARM,i)
                    yield common.timeout(x,p,plan,CASE,s,ARM,i,formal,
                        H/"recovery-exact-v1/slots"/key,isolation[f"{s}/{ARM}"],
                        linux_binding if s == 310019 else None)
                else:
                    if s in moved and i == moved[s][0]:
                        yield power(s,i,moved[s][1],slot)
                        continue
                    x.require(not any((slot/n).exists() for n in ("started.json","response.json","mass.json")),
                              f"Conflicting claim {s}/{i}")
                    if s == 155921:
                        gaps.append(common.KEY.format(CASE,s,ARM,i))
                    elif s == 310019:
                        yield common.regular(x,p,linux_plan,linux/CASE,CASE,s,ARM,i,"server-continuation")
                    else:
                        x.require(s in moved and i > moved[s][0],f"Missing unexpected slot {s}/{i}")
                        yield common.regular(x,p,plan,moved[s][1],CASE,s,ARM,i,"server-continuation")
    catalog = common.shard(out,CASE,"archsbo-server",stream(),limit=150)
    x.require(sum(catalog.values()) == 1065 and len(gaps) == 55, "Case A server coverage differs")
    write(out/"index.json",dict(shards=catalog,windows_expected=gaps,code=CODE))
    print("VERIFIED_CASE_A_ARCHSBO_SERVER",sum(catalog.values()), flush=True)


def merge(server_root, workstation, five_root, out):
    import local_continuation as local
    x = local.x
    x.require(x.base.git("rev-parse","HEAD") == CODE, "Wrong Windows checkout")
    x.base.PHYSICAL = local.PHYSICAL
    os.environ["X57_R9_PHYSICAL"] = str(local.PHYSICAL)
    x.base.verify_base()
    plan = read(server_root/"formal-plan.json")
    p, fresh = x.make_plan(local.PHYSICAL,"A",CODE,90)
    plan_matches(x, plan, fresh, ("physical","contract","external_python"))
    wplan = read(workstation/CASE/"plan.json")
    wp, wfresh = x.make_plan(local.PHYSICAL,"A",CODE,12)
    plan_matches(x,wplan,wfresh,("external_python",))
    plan_matches(x,plan,wplan,("physical","contract","external_python","workers"))
    index = read(server_root/"index.json")
    winzip = workstation/"verified-checkpoints/checkpoint-n64.zip"
    manifest = common.verify_zip(winzip,winzip.with_suffix(".sha256.json"))
    binding = common.admissions(workstation/"admitted.json")[CASE,155921,ARM]
    baseline = workstation/CASE/"imported"/"155921"/ARM/"n9.json"
    x.require(sha(baseline) == manifest[baseline.relative_to(workstation).as_posix()]
              and x.digest(read(baseline)["row"]) == binding["row_digest"], "Changed Windows N9 binding")
    out.mkdir()
    shutil.copy2(__file__,out/Path(__file__).name)
    shutil.copy2(common.__file__,out/Path(common.__file__).name)
    for f in server_root.iterdir():
        if f.is_file():
            shutil.copy2(f,out/f.name)
    write(out/"workstation-plan.json",wplan)
    write(out/"workstation-admission.json",dict(admission=binding,archive_sha256=sha(winzip),
                                                imported_n9=read(baseline)))

    rows, origins, counts, checks = {}, {}, Counter(), []
    def admit(r, arch=False):
        case,s,a,i = r["key"].split("/")
        key = int(s),a,int(i)
        row = r["row"]
        x.require(case == CASE and key not in rows and (a == ARM) == arch, f"Bad unique slot {key}")
        x.audit_row(plan,row,*key)
        if arch:
            v = r["receipts"]
            rq = x.digest(json.loads(v["request.json"]))
            response = common.sha256(v["response.json"].encode()).hexdigest()
            mass = json.loads(v["mass.json"])
            x.require(response == mass["response_sha256"] == row["response_sha256"]
                      and rq == mass["request_hash"] == json.loads(v["started.json"])["request_hash"],
                      f"Raw receipt mismatch {key}")
            prop = row["proposal"]
            checks.append(dict(seed=int(s),evaluation=int(i),candidate_id=row["candidate_id"],
                trained=prop["native_surrogate_trained"],refused=len(prop["precheck_rejections"]),
                asks=prop["native_asks"],from_population=prop["from_native_population"],source=r["source"]))
            counts[r["source"]] += 1
        rows[key], origins[key] = x.compact(row), r["source"]
        return r
    for n,want in index["shards"].items():
        observed = sum(1 for r in common.records(server_root/n) if admit(r,True))
        x.require(observed == want, "Wrong server shard length")
    x.require(rows[155921,ARM,9] == x.compact(read(baseline)["row"]), "Windows N9 feedback differs")
    def windows():
        for key in index["windows_expected"]:
            _,s,a,i = key.split("/")
            x.require(s=="155921" and a==ARM and 10<=int(i)<=64,"Wrong Windows cohort")
            folder = workstation/CASE/"tasks"/s/a/i
            for filename in common.FILES[:7]:
                f = folder/filename
                x.require(sha(f) == manifest[f.relative_to(workstation).as_posix()], "Unsealed Windows receipt")
            yield admit(common.regular(x,wp,wplan,workstation/CASE,CASE,int(s),a,int(i),
                                      "workstation-continuation"),True)
    win_catalog = common.shard(out,CASE,"archsbo-workstation",windows(),limit=150)
    sums = dict(line.split("  ",1)[::-1] for line in (five_root/"SHA256SUMS.txt").read_text().splitlines())
    source_files = {}
    for name,want in read(five_root/CASE/"report.json")["archive_shards"].items():
        f = five_root/CASE/name
        digest=sha(f)
        x.require(digest == sums[f"{CASE}/{name}"], "Changed five-method source shard")
        source_files[name]=digest
        x.require(sum(1 for r in common.records(f) if admit(r)) == want, "Five-method source count differs")
    write(out/"five-method-source.json",dict(commit=FIVE,path=FIVE_PATH,
          manifest_sha256=sha(five_root/"SHA256SUMS.txt"),source_files=source_files))
    expected={(s,a,i) for s in x.SEEDS for a in ("shared",*x.ARMS)
              for i in (range(1,9) if a=="shared" else range(9,65))}
    x.require(set(rows)==expected and len(rows)==6880 and sum(counts.values())==1120,"Wrong combined coverage")
    stats, traces, bounds = [], [], []
    for s in x.SEEDS:
        for a in x.ARMS:
            series=[rows[s,"shared",i] for i in range(1,9)]+[rows[s,a,i] for i in range(9,65)]
            x.report_series(SimpleNamespace(p=p),s,a,series,stats,[],traces,bounds)
    for t in traces:
        t["source"]=origins[t["seed"],"shared" if t["evaluation"]<=8 else t["arm"],t["evaluation"]]
    for name, table in (("external_checkpoints",stats),("external_trajectories",traces),
                         ("boundary",bounds),("archsbo_audit",checks)):
        if table:
            x.run.table(out/f"{name}.csv",table)
    for tag, seeds in (("",x.SEEDS),("_old",x.OLD),("_new",x.NEW)):
        x.run.table(out/f"external_paired{tag}.csv",
                    x.run.analysis.pairs([r for r in stats if r["seed"] in seeds],"A"))
    write(out/"report.json",dict(code=CODE,case=CASE,seeds=x.SEEDS,checkpoints=x.NODES,arms=x.ARMS,
          archsbo_included=True,archsbo_n64_trajectories=20,n64_trajectories=120,observations=6880,
          archived_archsbo_online=1120,shared_initializations_referenced=160,
          counts_by_source=counts,archsbo_shards={**index["shards"],**win_catalog},
          five_method_commit=FIVE,generated_utc=datetime.now(timezone.utc).isoformat(),
          new_calls_during_archive=0))
    (out/"README.md").write_text(
        "# Case A External20: ArchSBO N64 and six-method comparisons\n\n"
        "All 20 seeds have reached N64. The raw shards contain all 1,120 ArchSBO online "
        f"observations. The 160 shared initializations and five other arms reference commit `{FIVE}`; "
        "see `five-method-source.json` for source hashes. Comparisons for all six arms cover "
        "N16/N32/N48/N64 and separate the six development and 14 independent seeds. "
        "The diagnostic replays confirm the original propulsion rejection; they are not extra optimizer "
        "observations. Case B is outside this archive.\n",encoding="utf-8")
    (out/"SHA256SUMS.txt").write_bytes(
        "".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.iterdir())).encode("utf-8"))
    print("VERIFIED_CASE_A_ARCHSBO_N64",20,1120,6880,dict(counts),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("server","merge"))
    parser.add_argument("paths",type=Path,nargs="+")
    args=parser.parse_args()
    (server if args.mode=="server" else merge)(*args.paths)
