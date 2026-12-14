"""Read frozen X-57 ledgers. No training, proposal generation or physics calls."""
from pathlib import Path
import csv
import gzip
import json
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from ra_lsbo.x57_residual import screened

INIT = "ce3b3cfc380b7c925dc8108a36e79c59783f4b2e:results/x57-cold-nested-four-fresh-20261211-210347"
SINGLE = "f01a6f89b3ee10d56b0c35aa99c7a89b7dca24df:results/x57-multirisk-c97fa131ca"
TWO = "8af53daf10ae791e58013e0a7a2c0875b2061f8e:results/x57-lookahead-online-33eada1b72"
ARMS = ('direct','residual','precommit','adaptive')


def get(ref,file):
    return subprocess.check_output(['git','show',ref+'/'+file],cwd=ROOT)


def history(ref,seed):
    raw = gzip.decompress(get(ref,f'calls_{seed}.jsonl.gz'))
    return [screened(r) for r in map(json.loads,raw.splitlines()) if r['event']=='settled' and r['seed']==seed]


def branch(d):
    return tuple(sorted(d.items()))


def key(r):
    return branch(r['candidate']['discrete'])


def energy(r):
    return r['feedback']['objective_Wh']


def feasible(r):
    return r['feedback']['usable']


def margin(r):
    return r['feedback']['constraints']['stall_speed']


def best(rows):
    return min(filter(feasible, rows),key=energy)


def only_stall(r):
    return (margin(r) is not None and margin(r)>0 and all(
        x is not None and x<=0 for k,x in r['feedback']['constraints'].items() if k!='stall_speed'))


def local(r):
    return [branch(m['discrete']) for m in r['proposal']['local_search_reports']]


def record(seed,arm,rows,direct):
    top = best(rows)
    before = rows[:top['evaluation']-1]
    evidence = [r['evaluation'] for r in before if key(r)==key(top) and only_stall(r)
                and energy(r) is not None and energy(r)<energy(top)]
    late = rows[32:]
    gain = energy(best(rows[:32]))-energy(top)
    changes = []
    for i in range(32,64):
        r = rows[i]
        incumbent = best(rows[:i])
        if feasible(r) and energy(r)<energy(incumbent):
            changes.append((energy(incumbent)-energy(r),key(incumbent)!=key(r)))
    if abs(sum(g for g,_ in changes)-gain)>1.e-6:
        raise ValueError("Inconsistent incumbent changes")
    return dict(seed=seed,arm=arm,best_Wh=energy(top),best_at=top["evaluation"],
                best_discrete=json.dumps(top['candidate']['discrete'],sort_keys=True),
                best_slack_mps=-margin(top),best_predicted_stall_pass=top['proposal']['prediction']['engineering_probabilities']['stall_speed'],
                best_branch_seen_by_32=any(key(r)==key(top) for r in rows[:32]),
                earlier_cheaper_stall_only_same_branch=json.dumps(evidence),
                late_usable=sum(map(feasible,late)),
                late_near_usable=sum(feasible(r) and -margin(r)<=.1 for r in late),
                late_coverage=sum(r['proposal'].get('coverage_target') is not None for r in late),
                late_local_twice=sum(len(local(r))==2 for r in late),
                late_direct_winner_branch_local=sum(key(direct) in local(r) for r in late),
                late_direct_winner_branch_evaluated=sum(key(direct)==key(r) for r in late),
                late_refreshes=len(changes),late_switch_refreshes=sum(k for _,k in changes),
                late_gain_Wh=gain,late_switch_gain_Wh=sum(g for g,k in changes if k))


def main(out):
    plans = [json.loads(get(src,'run_plan.json')) for src in (SINGLE,TWO)]
    for k in ('shared_hashes','seeds','target_Wh','stall_limit_mps','config_sha256','shared_archive'):
        if plans[0][k]!=plans[1][k]:
            raise ValueError(k)
    expected = {(r['seed'],r['arm']):r['best_Wh'] for ref in (SINGLE,TWO)
                for r in json.loads(get(ref,'report.json'))['results']}
    data = []
    for s in plans[0]['seeds']:
        init = [r for r in history(INIT,s) if r['arm']=='shared' and r['evaluation']<=8]
        online = history(SINGLE,s)+history(TWO,s)
        paths = {a:sorted(init+[r for r in online if r['arm']==a],key=lambda r:r['evaluation']) for a in ARMS}
        for a,rows in paths.items():
            if [r['evaluation'] for r in rows]!=list(range(1,65)) or any(not r['charged'] or r['backend']!='rcaide' for r in rows):
                raise ValueError((s,a))
            if energy(best(rows))!=expected[s,a]:
                raise ValueError("Archive result mismatch")
            data.append(record(s,a,rows,best(paths['direct'])))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'trajectories.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
    result = {}
    for a in (*ARMS,'pooled'):
        rows=[r for r in data if a=='pooled' or r['arm']==a]
        count = {k:sum(r[k] for r in rows) for k in data[0] if k.startswith('late_')}
        result[a]=dict(n=len(rows),within_01=sum(r['best_slack_mps']<=.1 for r in rows),
                       median_slack=statistics.median(r['best_slack_mps'] for r in rows),
                       p_below_half=sum(r['best_predicted_stall_pass']<.5 for r in rows),
                       unseen_32=sum(not r['best_branch_seen_by_32'] for r in rows),
                       same_branch_cheaper_stall=sum(r['earlier_cheaper_stall_only_same_branch']!='[]' for r in rows),
                       **count)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
