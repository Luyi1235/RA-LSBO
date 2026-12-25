"""One isolated seed, always initialized from the frozen N8 records."""
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import monotonic
import fcntl
import signal
import json
import os
import sys

from bridge import HERE, MANIFEST, Problem, initial, project, digest, require, violations
from baselines import Baseline
from kpls_protocol import ARM
from kpls_watch import service
from cbo_interface import ARMS, TIMEOUT, choose, cold_reason, observation, decode


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, allow_nan=False, default=lambda x:x.item())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def guarded_ask(engine):
    # Same ArchSBO deadlines as X-57. On timeout isolate this trajectory.
    def expire(*args):
        raise TimeoutError("ArchSBO idle or total proposal limit")
    deadline = monotonic()+7200
    def reset(*args):
        left = deadline-monotonic()
        if left <= 0:
            expire()
        signal.setitimer(signal.ITIMER_REAL,min(1800.,left))
    previous = signal.signal(signal.SIGALRM,expire)
    try:
        reset()
        return engine.ask(on_gate=reset)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


def simulate(seed, arm, folder, check, end, evaluate):
    from screened import Screened, SCREENED_METHODS
    p = Problem()
    p.verify_frozen()
    rows = initial(p,seed)
    seen = {r["candidate_id"] for r in rows}
    run = folder/f"{seed}-{arm}"
    run.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((run/"lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = {}
        if arm == ARM:
            from arch import Policy, VERSIONS
            pins = {k:version(k) for k in VERSIONS}
            require(pins == VERSIONS, "ArchSBO versions")
            engine = Policy(p, seed, rows)
            if check:
                return engine.check_fit()
        elif arm in ARMS:
            exe = os.environ[arm.upper()+"_PYTHON"]
            init = dict(seed=seed, arm=arm, source=os.environ[arm.upper()+"_SOURCE"])
            pins, exchange = stack.enter_context(service(HERE/"cbo_native.py",exe,run/"native.log",
                init,None,idle=TIMEOUT,slot=TIMEOUT))
            require(pins["ref"]==json.loads((HERE/"cbo_sources.json").read_text())[arm]["ref"],"Upstream ref")
            if check:
                data = [observation(p,r) for r in rows]
                if not cold_reason(arm,data):
                    reply = exchange({"rows":data},9)
                    c = decode(p,reply["u"])
                    return dict(first=p.key(c),pins=pins,precheck=p.precheck(c),
                                duplicate=p.key(c) in seen,internal_random=reply["internal_random"])
        elif arm in SCREENED_METHODS:
            engine = Screened(p,seed,arm,rows)
        else:
            require(arm in ("mixed_variable_ga","random_search"),"Bad arm")
            engine = Baseline(p,seed,rows,[],arm=="mixed_variable_ga")
        signature = dict(seed=seed,arm=arm,manifest=MANIFEST,initial=digest(rows),pins=pins,
                         code=os.environ["V04_CODE"])
        previous = digest(signature)
        if not check:
            pending = run/"pending.json"
            require(not pending.exists(), "Unresolved dispatch. Inspect pending.json and journal before recovery")
            files = sorted(run.glob("N*.json"))
            require([x.name for x in files]==[f"N{n:02d}.json" for n in range(9,9+len(files))]
                    and len(files)<=56,"Gap or invalid journal")
            header = run/"header.json"
            if header.exists():
                require(json.loads(header.read_text())==signature, "Changed code, data or optimizer")
            else:
                require(not files,"Missing header")
                dump(header,signature)
        for first in range(9, (9 if check else end)+1, 8 if arm=="mixed_variable_ga" else 1):
            before = monotonic()
            p.checks = 0
            if arm in ARMS:
                batch = [choose(p,seed,arm,rows,exchange)]
            elif arm in SCREENED_METHODS or arm == ARM:
                batch = [guarded_ask(engine) if arm==ARM else engine.ask()]
            else:
                batch = engine.propose(8 if engine.genetic else 1)
            elapsed, checks = monotonic()-before, p.checks
            additions = []
            for index,item in enumerate(batch):
                n = first+index
                point = item["candidate"]
                key = digest(point)
                x = p.vector(point)
                require(n==len(rows)+1+(index if check else 0) and key not in seen and point==p.decode(x)
                        and not violations(p.precheck(point)), "Noncanonical, repeated or rejected point")
                seen.add(key)
                if check:
                    continue
                slot = run/f"N{n:02d}.json"
                dispatch = dict(seed=seed, arm=arm, n=n, previous=previous, point=point,
                                proposal=item["proposal"], asks_seconds=elapsed if index==0 else 0.,
                                screening_calls=checks if index==0 else 0)
                if slot.exists():
                    saved = json.loads(slot.read_text())
                    require(all(saved[k]==dispatch[k] for k in ("arm","seed","n","previous","point"))
                            and saved["raw"]["x"]==x.tolist() and saved["raw"]["n"]==n
                            and saved["seal"]==digest({k:v for k,v in saved.items() if k!="seal"}),
                            "Divergent replay or damaged receipt")
                    row = project(p,seed,arm,saved["raw"])
                else:
                    dump(pending,dispatch)
                    start = monotonic()
                    raw = dict(n=n,**evaluate(x))
                    row = project(p,seed,arm,raw)
                    require(row["candidate"]==point,"Physical candidate mismatch")
                    saved = dict(dispatch,raw=raw,evaluation_seconds=monotonic()-start)
                    saved["seal"] = digest(saved)
                    dump(slot,saved)
                    pending.unlink()
                previous = saved["seal"]
                rows.append(row)
                additions.append(row)
            if check:
                return dict(proposals=len(batch), first=digest(batch[0]["candidate"]),pins=pins,
                            fallback=batch[0]["proposal"].get("fallback_reason"))
            if arm in SCREENED_METHODS or arm == ARM:
                engine.tell(additions[0])
            elif arm not in ARMS:
                engine.tell_generation(additions)
            if len(rows) in (16,32,48,64):
                print("N",len(rows),previous,flush=True)
                dump(run/f"done-{len(rows)}.json",dict(last=previous))
        return dict(evaluations=len(rows),last=previous)


if __name__ == "__main__":
    mode, seed, arm, folder, end = sys.argv[1:]
    require(mode in ("check","run") and int(end) in (16,32,48,64),"Bad CLI")
    callback = None
    if mode=="run":
        from domain import call as callback
    result = simulate(int(seed),arm,Path(folder),mode=="check",int(end),callback)
    print(json.dumps(result,allow_nan=False),flush=True)
