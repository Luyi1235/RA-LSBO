"""Development check of boundary admission vs immediate selection on frozen rosters."""
from pathlib import Path
import json
import sys
from statistics import mean
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.x57_lookahead import run as archived
import numpy as np
from scipy.special import log_ndtr
import torch
from ra_lsbo.x57_residual import STALL

BETA = 1.


@torch.no_grad()
def evaluate(model,rep,problem,held,seed,history,k,donor,incumbent):
    ids = sorted(held)
    pts = [problem.candidate_class(**held[i]["candidate"]) for i in ids]
    x = rep.features(pts)
    raw = model.native.native
    gp, cut = raw.constraints[STALL]
    p = gp.posterior(((x-raw.offset)/raw.scale).unsqueeze(-2))
    z = ((cut-p.mean)/p.variance.clamp_min(1.e-12).sqrt()).flatten().numpy()
    joint = model.score(x).reshape(-1)
    opportunity = joint-log_ndtr(z)
    optimistic = np.where(z>=-BETA,opportunity,-np.inf)
    if not np.isfinite(optimistic).any():
        optimistic = joint
    keys = [problem.space.branch_key(c.discrete) for c in pts]
    record = dict(seed=seed,prefix=k,donor=donor,history=history)
    for name,scores in [("joint",joint),("optimistic",optimistic)]:
        order = np.argsort(-scores,kind="stable")
        branches = list(dict.fromkeys(keys[int(i)] for i in order if np.isfinite(scores[i])))[:2]
        first = int(order[0])
        # Only after admission and ranking: retrospective realized gain and branch oracle.
        def reward(i):
            fb = held[ids[i]]["feedback"]
            return max(0.,incumbent-fb["objective_Wh"]) if fb["usable"] else 0.
        record[name]=dict(first=ids[first],gain=reward(first),feasible=held[ids[first]]["feedback"]["usable"],
             branches=branches,oracle=max(reward(i) for i in range(len(ids)) if keys[i] in branches))
    return record


def report(records):
    out={}
    for name in ('direct','residual'):
        rows=[r for r in records if r['risk_model']==name]
        result=dict(n=len(rows),changed_first=sum(r['optimistic']['first']!=r['joint']['first'] for r in rows),
                    changed_admission=sum(set(map(tuple,r['optimistic']['branches']))!=set(map(tuple,r['joint']['branches'])) for r in rows))
        for key in ('gain','oracle','feasible'):
            delta=[r['optimistic'][key]-r['joint'][key] for r in rows]
            result[key]=dict(mean_difference=mean(delta),wins=sum(x>0 for x in delta),ties=delta.count(0),
                             losses=sum(x<0 for x in delta))
        out[name]=result
    return out


if __name__=='__main__':
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    records,errors=[],[]
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        archived.prepare(work)
        archived.evaluate=evaluate
        for history in archived.HISTORIES:
            for seed in archived.SEEDS:
                batch=archived.job(work,seed,history,archived.FROZEN)
                records.extend(batch['records'])
                errors.extend(batch['errors'])
                print("SPLIT",history,seed,report(records),flush=True)
    data=dict(source=archived.SOURCE,initial=archived.INIT,max_error=max(errors),summary=report(records),new_calls=0)
    (folder/'heldout.json').write_text(json.dumps(data,indent=2)+'\n')
    import gzip
    (folder/'decisions.json.gz').write_bytes(gzip.compress(json.dumps(records,allow_nan=False).encode(),mtime=0))
