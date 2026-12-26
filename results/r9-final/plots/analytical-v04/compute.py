from pathlib import Path
import csv, numpy as np
root=Path(__file__).resolve().parent
data=root/'data'
def read(name):
 with (data/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows):
 with (data/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
final=read('paper_n64');summary=read('paper_summary');seedrows=read('paper_per_seed');obs=read('evaluations')
assert len(final)==11 and len(summary)==44 and len(seedrows)==880 and len(obs)==14080
ext=[r['method'] for r in final if r['study']!='ablation'];abl=['RA-LSBO','A1','A2','A3'];methods=ext+abl[1:]
seeds=range(530001,530021);x=np.arange(1,65)
lookup={(r['method'],int(r['seed']),int(r['n'])):r for r in obs};assert len(lookup)==len(obs)
results={};curves=[];best={};stats=[]
for m in methods:
 def matrix(col):return np.array([[float(lookup[m,s,n][col] or 'nan') for n in x] for s in seeds])
 ok=matrix('feasible');complete=matrix('complete');minutes=matrix('minutes');assert np.all(ok<=complete)
 vals=np.minimum.accumulate(np.where(ok,minutes,np.inf),axis=1);vals[~np.isfinite(vals)]=np.nan;best[m]=vals
 for n in x:
  a=vals[:,n-1];a=a[np.isfinite(a)]
  curves.append(dict(method=m,n=n,solved=len(a),mean=a.mean() if len(a) else '',q25=np.percentile(a,25) if len(a) else '',q75=np.percentile(a,75) if len(a) else '',complete_pct=100*complete[:,8:n].mean() if n>8 else '',feasible_pct=100*ok[:,8:n].mean() if n>8 else ''))
 for row in [r for r in seedrows if r['method']==m]:
  j=int(row['seed'])-530001;n=int(row['budget']);assert ok[j,8:n].sum()==int(row['online_usable'])
  np.testing.assert_allclose(vals[j,n-1],float(row['best'] or 'nan'),rtol=1e-12)
 for row in [r for r in summary+final if r['method']==m]:
  n=int(row['budget']);a=vals[:,n-1];a=a[np.isfinite(a)];assert len(a)==int(row['solved'])
  np.testing.assert_allclose([a.mean(),a.std(ddof=1),*np.percentile(a,[25,50,75]),ok[:,8:n].mean()*100],[float(row[k]) for k in ['mean','sd','q25','median','q75','online_usable_pct']],rtol=1e-11)
 row=next(r for r in final if r['method']==m)
 results[m]=dict(method=m,solved=int(row['solved']),mean=float(row['mean']),sd=float(row['sd']),completed=int(complete[:,8:].sum()),feasible=int(ok[:,8:].sum()),online=1120,complete_pct=complete[:,8:].mean()*100,feasible_pct=ok[:,8:].mean()*100,AUC='',Brier='')
ends=np.concatenate([best[m][:,-1] for m in abl]);targets=np.linspace(ends.min(),ends.max(),101)
att={}
for m in abl:
 att[m]=(best[m][:,:,None]<=targets).mean((0,2))*100;results[m]['AUC']=att[m].mean()
for r in curves:r['ablation_target_attainment_pct']=att[r['method']][r['n']-1] if r['method'] in abl else ''
import gzip,json
Y=np.array(json.loads((data/'holdout_y.json').read_text()));H={};per=[]
assert Y.shape==(1091,) and Y.sum()==208 and np.isin(Y,[0,1]).all()
with gzip.open(data/'predictions.jsonl.gz') as f:
 for line in f:
  m,s,n,err,v,pr=json.loads(line);m='RA-LSBO' if m=='RA' else m
  q=np.array(pr);assert q.shape==Y.shape and np.all((q>=0)&(q<=1))
  val=np.mean((q-Y)**2);assert abs(v-val)<1e-12 and err<1e-6
  H[m,s,n]=val;per.append(dict(method=m,seed=s,n=n,brier=val,mean_prediction=q.mean(),actual=Y.mean(),replay_error=err if n!=64 else ''))
assert len(H)==len(per)==400
write('holdout_per_seed',per);hs=[]
for m in abl:
 for n in [8,16,32,48,64]:
  vals=np.array([H[m,s,n] for s in seeds]);hs.append(dict(method=m,n=n,mean=vals.mean(),sd=vals.std(ddof=1),seeds=20,test_points=len(Y)))
 results[m]['Brier']=vals.mean()
 print(m,[round(float(r['mean']),5) for r in hs if r['method']==m])
write('holdout_summary',hs)
write('curves',curves);write('statistics',list(results.values()))
print('Targets',targets[[0,-1]])
for m in methods:print(m,*(round(float(results[m][k]),4) if results[m][k]!='' else '-' for k in ['complete_pct','feasible_pct','AUC','Brier']),np.round(np.nanmean(best[m][:,[7,15,39,63]],axis=0),2))
