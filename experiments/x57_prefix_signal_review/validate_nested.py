"""Validate the frozen ranking probe on the fresh X-57 nested-four shared designs.
From repo root: python -B experiments/x57_prefix_signal_review/validate_nested.py --output NEW_DIR
Requires both results commits in the same Git object store. No RCAIDE calls.
"""
import argparse
import csv
import gzip
import io
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import run as frozen

SHA = 'ce3b3cfc380b7c925dc8108a36e79c59783f4b2e'
FOLDER = 'results/x57-cold-nested-four-fresh-20261211-210347'


def blob(name):
    return subprocess.check_output(['git', 'show', f'{SHA}:{FOLDER}/{name}'], cwd=frozen.ROOT)


def table(name):
    return list(csv.DictReader(io.StringIO(blob(name).decode('utf-8-sig'))))


def audit():
    plan = json.loads(blob('run_plan.json'))
    assert plan['target_Wh'] == 47500 and plan['terminal_cap_Wh'] == frozen.CAP
    assert plan['distance_nmi'] == 47.5 and not plan['history_reused']
    arms = plan['initial_by_arm']
    assert len(arms) == 4 and len(set(plan['seeds'])) == 6
    checkpoints = (8, 16, 32, 64)
    checks = {(int(r['seed']), r['arm'], t): r for t in checkpoints for r in table(f'per_seed_{t}.csv')}
    assert len(checks) == 96
    fresh, trajectories, events, divergence = [], [], Counter(), []
    calls = set()
    for seed in plan['seeds']:
        rows = {}
        for line in gzip.decompress(blob(f'calls_{seed}.jsonl.gz')).splitlines():
            r = json.loads(line)
            if 'feedback' not in r:
                continue
            assert r['seed'] == seed and r['charged'] and r['call_id'] not in calls
            calls.add(r['call_id'])
            key = (r['arm'], r['evaluation'])
            assert key not in rows
            rows[key] = (r['candidate_id'], r['feedback'])
            if r['arm'] == 'shared':
                fresh.append(frozen.initial_record(r))
            events[r['arm'] + '/' + r['feedback']['outcome']] += 1
        for arm, n in arms.items():
            trace = [rows['shared' if i <= n else arm, i][1] for i in range(1, 65)]
            for t in checkpoints:
                feasible = [(i, f['objective_Wh']) for i, f in enumerate(trace[:t], 1) if f['usable']]
                first = next((i for i, e in feasible), None)
                target = next((i for i, e in feasible if e <= plan['target_Wh']), None)
                best = min((e for i, e in feasible), default=None)
                old = checks[seed, arm, t]
                for k, v in [('first_feasible', first), ('first_target', target), ('best_Wh', best)]:
                    assert (float(old[k]) if old[k] else None) == v
                trajectories.append(dict(seed=seed, arm=arm, checkpoint=t, first_feasible=first,
                                         first_target=target, best_Wh=best, feasible_count=len(feasible)))
        for n in (8, 16):
            diffs = [i for i in range(n+1, 65) if rows[f'n{n}_sign', i][0] != rows[f'n{n}_interval', i][0]]
            divergence.append(dict(seed=seed, n=n, first_different_candidate=min(diffs, default=None)))
    assert len(calls) == plan['expected_calls'] == 1344
    assert len(fresh) == len({r['key'] for r in fresh}) == 96
    audits = table('sign_rerank_64.csv')
    assert len({(r['seed'], r['evaluation']) for r in audits}) == len(audits) == 48
    assert all(r['arm']=='n8_interval' and 9 <= int(r['evaluation']) <= 16 and r['status']=='paired' for r in audits)
    summary = dict(archive=SHA, training=frozen.ARCHIVE, events=events, divergence=divergence,
                   sign_rerank_changed=[(r['seed'], r['evaluation']) for r in audits if r['changed']=='True'],
                   energy_ok=sum(r['energy_ok'] for r in fresh))
    return sorted(fresh, key=lambda r:(r['seed'],r['i'])), trajectories, summary


def validate(old, fresh):
    assert len({r['key'] for r in old + fresh}) == 288
    records = old + fresh
    test = np.arange(len(records)) >= len(old)
    layouts = np.array([r['design']['discrete']['prop_layout'] for r in fresh])
    # The same training sets, kernel, GP and ridge penalties as in the old probe.
    for n in (8, 16, 32):
        for seed in sorted({r['seed'] for r in old}):
            train = (~test) & np.array([r['seed']==seed and r['i']<=n for r in records])
            assert train.sum() == n
            k = frozen.kernel(records, train)
            for m in ('ep_sign', 'ep_interval', 'complete_only_cruise', 'cruise_discharge'):
                if m.startswith('ep'):
                    scores = frozen.ep_ranking(records, train, test, k, m=='ep_interval')
                else:
                    fit = train & np.array([r['complete'] or m=='cruise_discharge' for r in records])
                    y = -np.array([r['cruise'] for r in records])[fit]
                    gram = k[fit][:,fit] + .1*np.eye(len(y))
                    scores = k[test][:,fit] @ np.linalg.solve(gram,y-y.mean()) if len(y) else np.zeros(len(fresh))
                assert np.isfinite(scores).all()
                for group in ['all'] + sorted(set(layouts)):
                    mask = np.ones(len(fresh),bool) if group=='all' else layouts==group
                    row = dict(n=n,train_seed=seed,method=m,group=group,heldout=int(mask.sum()))
                    for label in ('energy_ok','feasible'):
                        truth = np.array([r[label] for r in fresh],bool)[mask]
                        row[label+'_auc'] = frozen.auc(truth,scores[mask])
                        # Exploratory. Split ties at the top-ten boundary proportionally.
                        s = scores[mask]
                        cut = np.sort(s)[-10]
                        row[label+'_top10'] = truth[s>cut].sum() + (10-(s>cut).sum())*truth[s==cut].mean()
                    yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    target = parser.parse_args().output
    fresh, trajectories, summary = audit()
    old = frozen.read_archive()[0]
    result = list(validate(old,fresh))
    target.mkdir(parents=True,exist_ok=False)
    for name, rows in [('online', trajectories),('validation',result)]:
        with (target/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    (target/'audit.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print('Validated 1344 calls, 96 checkpoint rows, 96 distinct test designs.')


if __name__=='__main__':
    main()
