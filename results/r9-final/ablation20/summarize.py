"""Rebuild the paired tables from the R9 final archive with Python 3.9+."""
from pathlib import Path
import csv, statistics as st, hashlib, math
here=Path(__file__).resolve().parent
def read(path,sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha, path
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(name, rows):
    with (here/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def value(x):return float(x) if x else None
old={104729,130363,155921,196613,230003,262147}
hashes=['6ca89c81dcbc504c8b7ee876b5892d3b88ca277b217f359f5b37830b79ae2d6e','b04768df221af15f15925784c642ee2750d5d8095a5ce85928b1ea272023743f']
data=read(here/'archive/checkpoints.csv','37182cce731660aa6b23fe82e28b1851415c3630b89399bb55faf75eada7cc3c')
assert len(data)==600
out=[]; summary=[]
for c,h in zip('AB',hashes):
    ra=read(here.parent/'external20-five/archive'/('case'+c)/'external_checkpoints.csv',h)
    ra=[r for r in ra if r['arm']=='RA-LSBO']
    seeds={int(r['seed']) for r in ra}
    assert len(seeds)==20 and old<=seeds and len(ra)==80
    rr={(int(r['seed']),int(r['n'])):r for r in ra}
    x={(r['ablation'],int(r['seed']),int(r['checkpoint'])):r for r in data if r['case']==c}
    assert len(x)==300 and len(rr)==80
    sign=-1 if c=='A' else 1
    for a in ['A1','A2','A3']:
        for n in [16,32,48,64]:
            chunk=[]
            for s in sorted(seeds):
                ref=rr[s,n]; alt=x[a,s,n]; init=x[a,s,8]
                assert int(ref['initial_feasible'])==int(init['usable_observations'])
                assert int(alt['online'])==n-8 and int(alt['shared'])==8
                y=value(ref['best_value']); z=value(alt['best_score'])
                if z is not None:z*=sign
                assert (y is None)==(int(ref['feasible'])==0) and (z is None)==(int(alt['usable_observations'])==0)
                v=sign*(y-z) if y is not None and z is not None else None
                chunk.append(dict(case=c,ablation=a,algorithm=alt['algorithm'],budget=n,seed=s,cohort='original6' if s in old else 'added14',ra_best=y,ablation_best=z,ra_advantage=v,ra_online_usable=int(ref['feasible'])-int(ref['initial_feasible']),ablation_online_usable=int(alt['usable_observations'])-int(init['usable_observations'])))
            out.extend(chunk)
            for group in ['original6','added14','all20']:
                g=[r for r in chunk if group=='all20' or r['cohort']==group]
                paired=[r for r in g if r['ra_advantage'] is not None]
                dif=[r['ra_advantage'] for r in paired]
                m=st.mean(dif);z=st.mean(r['ablation_best'] for r in paired)
                if n==64:assert len(paired)==len(g)
                summary.append(dict(case=c,ablation=a,budget=n,cohort=group,seeds=len(g),ra_success=sum(r['ra_best'] is not None for r in g),ablation_success=sum(r['ablation_best'] is not None for r in g),paired=len(dif),ra_mean_paired=st.mean(r['ra_best'] for r in paired),ablation_mean_paired=z,mean_advantage=m,median_advantage=st.median(dif),relative_pct=100*m/z,wins=sum(d>0 for d in dif),ties=dif.count(0),losses=sum(d<0 for d in dif),online_slots_each=(n-8)*len(g),ra_online_usable=sum(r['ra_online_usable'] for r in g),ablation_online_usable=sum(r['ablation_online_usable'] for r in g)))
save('paired.csv',out)
save('summary.csv',summary)
