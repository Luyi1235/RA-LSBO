"""Descriptive correlation across complete Formal320 calls. Run at the repo root."""
import csv
import gzip
import json
import sys

from scipy.stats import pearsonr, spearmanr
from audit import blob

def main():
    rows = []
    for seed in json.loads(blob('run_plan.json'))['seeds']:
        for line in gzip.decompress(blob(f'calls_{seed}.jsonl.gz')).splitlines():
            r = json.loads(line)
            if r['event'] != 'settled' or r['feedback']['completion'] is not True:
                continue
            f = r['feedback']
            x = r['candidate']['discrete']
            y = f['objective_Wh']
            z = r['worker_result']['metrics']['terminal_energy_Wh']
            assert abs(z/47000 - 1 - f['constraints']['usable_energy']) < 1e-8
            rows.append((seed,x['prop_layout'],x['propeller_count'],y,z,f['usable']))
    assert len(rows) == 5965
    best = {s:min(r[3] for r in rows if r[0]==s and r[5]) for s in {r[0] for r in rows}}
    groups = [('all_complete', rows)]
    for col, name in [(1, 'layout'), (2, 'count')]:
        for value in sorted({r[col] for r in rows}):
            groups.append((f'{name}_{value}', [r for r in rows if r[col]==value]))
    groups += [('at_most_47500_Wh',[r for r in rows if r[3] <= 47500]),
               ('within_1pct_of_seed_best_feasible',[r for r in rows if abs(r[3]/best[r[0]]-1) <= .01])]
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['group','n','pearson','spearman','terminal_violations','feasible'])
    for name, group in groups:
        a,b = zip(*[(r[3],r[4]) for r in group])
        writer.writerow([name,len(group),round(pearsonr(a,b)[0],6),round(spearmanr(a,b)[0],6),
                         sum(e>47000 for e in b),sum(r[5] for r in group)])

if __name__ == '__main__':
    main()
