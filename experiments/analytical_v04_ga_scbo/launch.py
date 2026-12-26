"""Linux launcher. Default mode is an offline plan. --check never dispatches a mission."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
from importlib.metadata import version
import subprocess
import sys

BASE = Path(__file__).resolve().parent.parent / "analytical_v04_external"
sys.path.insert(0, str(BASE))

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("V04_ROOT", HERE.parents[1]/"results/r9-final/analytical-v04")).resolve()
RUNS = Path(os.environ["V04_V3_RUNS"]).resolve()
ARMS = ("ga_sbx_ri_v3", "scbo_local_v3")
SEEDS = tuple(range(530001,530021))
NODES = (16,32,48,64)
MANIFEST = "95535cdbd135002c170dbacfde8a9bda41ab2d43081dc38d4c71b957d197726f"


def cpus(ids):
    topology = {}
    for item in Path("/proc/cpuinfo").read_text().split("\n\n"):
        info = {k.strip():v.strip() for k,v in (line.split(":",1) for line in item.splitlines() if ":" in line)}
        if all(k in info for k in ("processor","physical id","core id")):
            topology[int(info["processor"])] = (info["physical id"],info["core id"])
    allowed = os.sched_getaffinity(0)
    selected = list(map(int,ids.split(","))) if ids else [min(allowed)]
    if (not set(selected)<=allowed or not set(selected)<=topology.keys() or
            len({topology[c] for c in selected})!=len(selected)):
        raise ValueError("Supply permitted CPU IDs, at most one per physical core")
    return selected


def checked():
    if hashlib.sha256((ROOT/"SHA256SUMS").read_bytes()).hexdigest()!=MANIFEST:
        raise ValueError("Wrong frozen v0.4 archive. Use an LF checkout")
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=ROOT,check=True)
    for line in (BASE/"requirements-main.txt").read_text().splitlines():
        name,pin=line.split("==")
        if name in ("scikit-learn", "scipy", "numpy", "pymoo") and version(name)!=pin:
            raise ValueError(f"Expected {name}=={pin}")
    source = sorted(p for root in (BASE,HERE) for p in root.iterdir() if p.suffix in (".py",".sh",".json",".txt"))
    os.environ["V04_CODE"]=hashlib.sha256(b"".join(p.name.encode()+b"\0"+p.read_bytes() for p in source)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for name in ("plan","check","run","summarize"):
        group.add_argument("--"+name, action="store_true")
    parser.add_argument("--cpus",help="Reserved logical CPU IDs, comma separated")
    parser.add_argument("--until",type=int,choices=NODES,default=64)
    parser.add_argument("--arms",choices=ARMS,nargs="+",default=list(ARMS))
    args = parser.parse_args()
    if len(set(args.arms))!=len(args.arms):
        parser.error("Duplicate arm")
    jobs = [(s,a) for a in args.arms for s in SEEDS]
    print(json.dumps(dict(archive=str(ROOT),results=str(RUNS),seeds=SEEDS,arms=args.arms,
        reused="20 RA trajectories and paired N8",trajectories=len(jobs),
        new_calls_to_node={n:len(jobs)*(n-8) for n in NODES if n<=args.until})))
    if not (args.check or args.run or args.summarize):
        return
    if not RUNS.is_absolute() or RUNS.is_relative_to(ROOT) or RUNS.is_relative_to(HERE):
        parser.error("Use a separate output directory")
    checked()
    if args.summarize:
        from summary import report
        report(ROOT,RUNS,SEEDS,ARMS,NODES,MANIFEST)
        from verify_v2 import verify
        verify(ROOT, RUNS, args.until, args.arms)
        return
    lanes = cpus(args.cpus)
    if args.run and not args.cpus:
        parser.error("For a run specify reserved IDs with --cpus")
    out = RUNS/("checks" if args.check else "receipts")
    out.mkdir(parents=True,exist_ok=True)
    mode = "check" if args.check else "run"
    if args.run:
        # A completed native search can take hours to replay. Verify its chain instead.
        from summary import read
        def needs_work(seed,arm):
            path = out/f"{seed}-{arm}"
            if (path/"pending.json").exists() or not (path/f"done-{args.until}.json").exists():
                return True
            try:
                _,nodes = read(out,seed,arm,[None]*8,MANIFEST,NODES)
                return args.until not in nodes
            except (KeyError,ValueError,OSError):
                return True
        jobs = [pair for pair in jobs if needs_work(*pair)]
        print("Trajectories still requiring work",len(jobs))
    with (ROOT/".external-build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run([sys.executable,"-B","build.py"],check=True,cwd=ROOT)
        def lane(cpu):
            failed = []
            for seed,arm in jobs[lanes.index(cpu)::len(lanes)]:
                log = out/f"{seed}-{arm}.log"
                cmd = ["taskset","-c",str(cpu),sys.executable,"-B","-u",str(HERE/"trial.py"),
                       mode,str(seed),arm,str(out),str(args.until)]
                with log.open("ab") as f:
                    status = subprocess.run(cmd,stdout=f,stderr=f).returncode
                if status:
                    failed.append((seed,arm))
                print(seed,arm,mode,"OK" if not status else f"ISOLATED {status} {log}",flush=True)
            return failed
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            bad = sum(pool.map(lane,lanes),[])
        print(json.dumps(dict(tasks=len(jobs),isolated=bad,mode=mode)))
        if bad:
            sys.exit(1)


if __name__=="__main__":
    main()
