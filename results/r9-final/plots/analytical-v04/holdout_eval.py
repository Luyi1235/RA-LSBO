from campaign import *
import csv,gzip,hashlib
from pathlib import Path
ep._truncated_moments=moments
fixed=[json.loads(l) for l in (ROOT/'holdout.jsonl').read_text().splitlines()]
X=np.array([r['x'] for r in fixed]);Y=np.array([r['feasible'] for r in fixed],int)
assert len(Y)==1091
print('holdout',len(Y),Y.mean(),flush=True)
old={}
with gzip.open(ROOT/'predictions.csv.gz','rt') as stream:
 for row in csv.DictReader(stream):
  old[int(row['seed']),int(row['test_id'])]=row
assert len(old)==20*len(Y)
for arm in ['RA','A1','A2','A3']:
 for seed in seeds:
  torch.manual_seed(seed)
  hist=[json.loads(l) for l in (ROOT/'logs'/f'{seed}-{arm}.jsonl').read_text().splitlines()]
  assert len(hist)==64 and not set(map(tuple,X)).intersection(tuple(r['x']) for r in hist)
  rep=StructuredRepresentation(Space(),EncoderSettings(joint_view='latent'),seed)
  for n in range(8,65,8):
   complete=[r for r in hist[:n] if r['complete']];learned=complete if arm=='A1' else hist[:n]
   obs=[NS(candidate=NS(discrete=d),result=NS(objective=r['minutes'],has_objective=lambda:True)) for d,r in zip(tags(np.array([r['x'] for r in complete]).reshape(-1,16)),complete)]
   rep.fit(obs,incremental=bool(rep.version))
   if n not in (8,16,32,48,64):continue
   points=np.vstack([np.array([r['x'] for r in learned]).reshape(-1,16),X]+([hist[n]['x']] if n<64 else []))
   x,branch=encode(rep,points)
   pred=risk(x,branch,learned,arm=='A2',seed)[0][:,3].exp().numpy()
   err=abs(pred[-1]-hist[n]['predicted_pass']) if n<64 else 0.
   assert err<1e-6,(arm,seed,n,err)
   pred=pred[:len(Y)]
   if n==8 and arm in ('RA','A2'):
    np.testing.assert_allclose(pred,[float(old[seed,i][arm]) for i in range(len(Y))],atol=1e-7)
   print(json.dumps([arm,seed,n,err,((pred-Y)**2).mean(),pred.tolist()]),flush=True)
