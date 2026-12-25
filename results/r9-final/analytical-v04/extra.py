"""Post hoc checks for layout competition and risk attribution."""
from domain import *
import pandas as pd
def main():
    t=pd.read_csv('grid.csv')
    q=t[t['mode']=='both'].pivot(index='i',columns='layout',values='time')
    available=q.notna().sum(axis=1)
    winner=q[available>0].idxmin(axis=1)
    print('all 5 present',sum(available==5),winner[available==5].value_counts().to_dict())
    print('Tip eligible',q.Tip.count(),'when present',winner[q.Tip.notna()].value_counts().to_dict())
    print('winners with one layout',winner[available==1].value_counts().to_dict())
    p=pd.read_csv('prediction.csv');v=p[p.scope=='unseen'].pivot(index='seed',columns='arm',values='brier')
    print('Brier wins',sum(v.RA<v.A2),sum(v.RA<v.N8_rate))
    test=set(tuple(json.loads(l)['x']) for l in Path('holdout.jsonl').read_text().splitlines())
    assert len(test)==1091
    for f in Path('logs').glob('*.jsonl'):
        assert not test.intersection(tuple(json.loads(l)['x']) for l in f.read_text().splitlines())
    a=pd.read_csv('paired.csv').query('n==64')
    print('v04 minus v03 same arm (s)',(60*(a.v04_RA-a.v03_RA)).median(),(60*(a.v04_A2-a.v03_A2)).median())
    z=pd.read_csv('nodes.csv').query('version=="v04" and n==64')
    print('solved per arm',z.groupby('arm').best.count())
    q=z.pivot(index='seed',columns='arm',values='active_ok');print('mean active',q.mean())
    print('RA minus A2 active',sum(q.RA>q.A2),sum(q.RA==q.A2),sum(q.RA<q.A2))
    h=pd.read_csv('stream.csv.gz')
    print(h[(h.version=='v04')&(h.n>8)].groupby('arm').accepted.mean())
    print('shared starts across v03/v04',sum(len(set(xx['index'][:8])&set(json.loads(Path('ref03/initial.json').read_text())[k]['index'][:8])) for k,xx in json.loads(Path('initial.json').read_text()).items()))
if __name__=='__main__':main()
