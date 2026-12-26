"""One isolated seed, always initialized from the frozen N8 records."""
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
import fcntl
import json
import os
import sys

from policies import GA, SCBO, Genetic, Local
from bridge import MANIFEST, Problem, initial, project, digest, require, violations
from worker import dump


def simulate(seed, arm, folder, check, end, evaluate):
    p = Problem()
    p.verify_frozen()
    rows = initial(p,seed)
    seen = {r["candidate_id"] for r in rows}
    run = folder/f"{seed}-{arm}"
    run.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((run/"lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(arm in (GA, SCBO), 'Unknown analytical arm')
        engine = (Genetic if arm == GA else Local)(p, seed, rows)
        signature = dict(seed=seed,arm=arm,manifest=MANIFEST,initial=digest(rows),pins={},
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
        for first in range(9, (9 if check else end)+1, 8 if arm==GA else 1):
            before = monotonic()
            p.checks = 0
            batch = engine.ask()
            elapsed, checks = monotonic()-before, p.checks
            additions = []
            for index,item in enumerate(batch):
                n = first+index
                point = item["candidate"]
                key = digest(point)
                x = p.vector(point)
                require(n<=64 and n==len(rows)+1+(index if check else 0) and key not in seen and point==p.decode(x)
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
                    require(all(saved[k]==dispatch[k] for k in ("arm","seed","n","previous","point","proposal"))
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
                return dict(proposals=len(batch), first=digest(batch[0]["candidate"]),pins={},
                            fallback=batch[0]["proposal"].get("fallback_reason"))
            engine.tell(additions)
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
