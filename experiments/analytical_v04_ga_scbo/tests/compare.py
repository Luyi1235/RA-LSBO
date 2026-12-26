"""Read-only N64 comparison. Supply the original archive's tables/per_seed.csv."""
import csv
import hashlib
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1] / 'validation'


def extract(path):
    with path.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if int(r['n'])==64]
    arms = {}
    for r in rows:
        vals = arms.setdefault(r['arm'],{})
        s = int(r['seed'])
        if s in vals:
            raise ValueError('Repeated seed')
        vals[s] = float(r['best_min']) if r['best_min'] else None
    if any(set(v) != set(range(530001,530021)) for v in arms.values()):
        raise ValueError('Incorrect seed set')
    return arms


def main(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!='6b6ca4ec891f39f4cd4d49a4f026ad22ee379a0c5f60b173d30e0def4ebbbb2f':
        raise ValueError('Expected archived per_seed.csv in original line endings')
    records = extract(path)
    for version in ['v2','v3','v4']:
        current = extract(ROOT/version/'per_seed.csv')
        if current.pop('RA')!=records['RA']:
            raise ValueError('Inconsistent reference')
        records.update(current)
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['arm','successful','mean_min','sample_sd_min','reference','pairs','wins',
                     'ties','losses','paired_seconds_arm_minus_reference'])
    for a,others in [('ga_sbx_v2',['mixed_variable_ga']),('scbo_local_v2',['scbo_screened_online']),
                     ('ga_sbx_ri_v3',['mixed_variable_ga','ga_sbx_v2']),
                     ('scbo_local_v3',['scbo_screened_online','scbo_local_v2']),
                     ('ga_sbx_ri_v4',['mixed_variable_ga','ga_sbx_v2','ga_sbx_ri_v3'])]:
        good = {s:v for s,v in records[a].items() if v is not None}
        for b in ['random_search']+others:
            diffs = [60*(v-records[b][s]) for s,v in good.items() if records[b][s] is not None]
            writer.writerow([a,len(good),mean(good.values()),stdev(good.values()),b,len(diffs),
                             sum(d < -1e-8 for d in diffs),sum(abs(d)<=1e-8 for d in diffs),
                             sum(d > 1e-8 for d in diffs),mean(diffs)])


if __name__=='__main__':
    main(Path(sys.argv[1]))
