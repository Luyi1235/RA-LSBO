"""Read all seven immutable analytical receipt archives. Do not extract or run their contents."""
import csv,hashlib,json,tarfile
from pathlib import Path
from collections import Counter
from statistics import median
HERE=Path(__file__).resolve().parent
EXT=HERE/'sources/analytical-external'
FROZEN=HERE/'analytical-v04'
def sha(b):return hashlib.sha256(b).hexdigest()
def seal(v):return sha(json.dumps(v,sort_keys=True,allow_nan=False).encode())
def manifest(p):
    return {s[66:]:s[:64] for s in p.read_text().splitlines()}
def verify(condition,where):
    if not condition:raise ValueError(where)
def read(p):
    with p.open(newline='') as stream:return list(csv.DictReader(stream))
for folder,fn in [(EXT,'SHA256SUMS.txt'),(FROZEN,'SHA256SUMS')]:
    for name,h in manifest(folder/fn).items():
        verify(sha((folder/name).read_bytes())==h,name)
report=json.loads((EXT/'report.json').read_text())
by_seed={(int(r['seed']),r['arm'],int(r['n'])):r for r in read(EXT/'tables/per_seed.csv')}
def metrics(s,a,rows):
    for n in [16,32,48,64]:
        k=by_seed[s,a,n]
        ok=[r for r in rows[:n] if r['feasible']]
        actual=(min((r['minutes'] for r in ok),default=None),ok[0]['n'] if ok else None,
                sum(r['feasible'] for r in rows[8:n]),sum(not r['complete'] for r in rows[8:n]))
        expected=(float(k['best_min']) if k['best_min'] else None,
                  int(k['first_feasible']) if k['first_feasible'] else None,int(k['feasible']),int(k['stopped']))
        verify(actual==expected,(s,a,n))
ra={s:[json.loads(line) for line in (FROZEN/f'logs/{s}-RA.jsonl').read_text().splitlines()] for s in report['seeds']}
for s in ra:metrics(s,'RA',ra[s])
result=[]
for a in report['outcomes']:
    expected=manifest(EXT/f'evidence/{a}.sha256')
    data={}
    with tarfile.open(EXT/f'evidence/{a}.tar.gz') as t:
        for item in t:
            if not item.isfile():continue
            b=t.extractfile(item).read()
            verify(sha(b)==expected.pop(item.name),item.name)
            if item.name.endswith('.json'):data[item.name]=json.loads(b)
    verify(not expected,a)
    counts=Counter()
    for s in ra:
        folder=f'receipts/{s}-{a}/'
        h=data[folder+'header.json']
        verify(h['manifest']==report['frozen_manifest_sha256'] and h['code']==report['fingerprint_by_arm'][a],folder)
        verify((h['seed'],h['arm'])==(s,a),folder)
        last=seal(h)
        rows=ra[s][:8];modes=['shared']*8
        for i in range(9,65):
            j=data[folder+f'N{i:02}.json'];tag=j.pop('seal')
            verify((j['seed'],j['arm'],j['n'],j['previous'])==(s,a,i,last) and tag==seal(j),(folder,i))
            last=tag
            if i in (16,32,48,64):verify(data[folder+f'done-{i}.json']['last']==tag,(folder,i))
            r=j['raw'];q=j['proposal']
            verify(r['n']==i and r['complete']==(r['minutes'] is not None) and
                   r['feasible']==(r['complete'] and r['final_kwh']<=47),r)
            if not r['complete']:verify(r['observed_kwh']>47 and r['final_kwh'] is None,r)
            if a=='scbo_local_v3':
                verify(q['method']==a and q['local_count']==q['candidate_count']==512
                       and q['global_fallback'] is False,(folder,i,'local pool'))
            reason=q.get('fallback_reason') or ('native_limit' if q.get('random_fallback') else 'none')
            if reason=='native_limit':
                verify(q['native_asks']==100 and len(q.get('precheck_rejections',q.get('refused',[])))==100,(folder,i))
            rows.append(r);counts[r['status']]+=1;modes.append(reason)
        metrics(s,a,rows)
        k=min((r for r in rows if r['feasible']),key=lambda r:r['minutes'],default=None)
        result.append(dict(seed=s,algorithm=a,online=56,limit100=modes.count('native_limit'),
                           no_feasible=modes.count('no_feasible'),zero_objective_std=modes.count('zero_objective_std'),
                           no_outer_fallback=modes.count('none'),best_evaluation=k['n'] if k else None,
                           best_origin=modes[k['n']-1] if k else 'unsolved'))
    verify(counts==report['outcomes'][a],a)
verify(len(result)==140 and sum(x['online'] for x in result)==7840,'coverage')
with (HERE/'tables/analytical_v04_fallbacks.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=result[0],lineterminator='\n')
    w.writeheader();w.writerows(result)
print('Verified 7,840 receipt seals and 640 checkpoint rows, including the frozen RA trajectories.')
