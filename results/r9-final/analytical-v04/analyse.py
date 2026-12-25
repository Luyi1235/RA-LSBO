"""Paired summaries and cross-checks. Run after both campaigns."""
from domain import *
import pandas as pd
from scipy.stats import binomtest
def compare(d):
    d=d.dropna()
    w=int((d>1e-8).sum());l=int((d< -1.e-8).sum());n=w+l
    stat=binomtest(w,n) if n else None
    ci=stat.proportion_ci(.95) if n else [np.nan]*2
    return dict(pairs=len(d),wins=w,ties=len(d)-n,losses=l,med_s=d.median(),avg_s=d.mean(),p=stat.pvalue if n else np.nan,ci_low=ci[0],ci_high=ci[1])
def main():
    events=[];nodes=[];opt=[]
    for ver,root,arms in [('v03',ROOT/'ref03',['RA','A2']),('v04',ROOT,['RA','A1','A2','A3','Sobol'])]:
        r=json.loads((root/'initial.json').read_text())
        for ss,ini in r.items():
            seed=int(ss)
            same=None
            for arm in arms:
                h=[json.loads(l) for l in (root/'logs'/f'{ss}-{arm}.jsonl').read_text().splitlines()]
                assert len(h)==64
                if same is None:same=h[:8]
                assert same==h[:8]
                assert [o['x'] for o in same]==ini['x'][:8]
                if arm=='Sobol':assert [o['x'] for o in h]==ini['x']
                seen=set();keys=set();ok=0;stop=0;best=None;first=None;nc=0;new=0;same_local=0
                for n,o in enumerate(h,1):
                    assert n==o['n']
                    x=np.array(o['x'])
                    t=tuple(int(v) for v in tags(x[None])[0])
                    z=x[:12].copy()
                    if t[3]<2:z[6]=0
                    if t[1]==0:z[7]=0
                    if t[2]==0:z[8]=0
                    key=(t,tuple(z));assert key not in keys
                    keys.add(key)
                    if not o['complete']:assert o['minutes'] is None and o['final_kwh'] is None and o['margin_upper_kwh']<0
                    if n>8:
                        ok+=o['feasible'];stop+=int(not o['complete'])
                        new+=t not in seen
                        if best and t==best_tag:same_local+=1
                        if arm!='Sobol':
                            assert o['screened']==384 and o['complete_n']==nc and o['learning_n']==(nc if arm=='A1' else n-1)
                            if arm=='A2' and t not in seen:assert o['predicted_pass']==.5
                            if arm=='A3':assert o['applied_log_risk']==0
                    seen.add(t);nc+=int(o['complete'])
                    if o['feasible'] and (best is None or best['minutes']>o['minutes']):
                        if not first:first=n
                        best=o;best_tag=t
                    data=dict(version=ver,seed=seed,arm=arm,n=n,best=best['minutes'] if best else np.nan,
                              layout=best['family'] if best else None,when=best['n'] if best else None,first=first,
                              active_ok=ok,stops=stop,visited=len(seen),new=new,on_best=same_local)
                    events.append(dict(**data,status=o['status'],family=o['family'],minutes=o['minutes'],accepted=o.get('accepted')))
                    if n in [8,16,32,48,64]:nodes.append(data)
                if best:opt.append(dict(version=ver,seed=seed,arm=arm,layout=best['family'],n=best['n'],minutes=best['minutes'],kwh=best['final_kwh'],**{'u'+str(i):v for i,v in enumerate(best['x'])}))
    df=pd.DataFrame(nodes);df.to_csv('nodes.csv',index=False)
    pd.DataFrame(opt).to_csv('incumbents.csv',index=False)
    pd.DataFrame(events).to_csv('stream.csv.gz',index=False)
    result=[];pair=[];changes=[]
    for j in [8,16,32,48,64]:
        z=df[df.n==j]
        t=z.pivot(index='seed',columns=['version','arm'],values='best')
        for (v,a),b in z.groupby(['version','arm']):
            d=(t[v,a]-t[v,'RA'])*60
            c=b.set_index('seed').active_ok-z[(z.version==v)&(z.arm=='RA')].set_index('seed').active_ok
            result.append(dict(version=v,n=j,arm=a,solved=b.best.count(),median=b.best.median(),q25=b.best.quantile(.25),q75=b.best.quantile(.75),
                **compare(d),active_ok=b.active_ok.sum(),stops=b.stops.sum(),pass_rate=b.active_ok.mean()/(j-8) if j>8 else np.nan,stop_rate=b.stops.mean()/(j-8) if j>8 else np.nan,
                more_pass=(c<0).sum(),equal_pass=(c==0).sum(),new=b.new.sum(),on_best=b.on_best.sum()))
        t.columns=['_'.join(m) for m in t.columns];t['n']=j
        for v in ['v03','v04']:t[v+'_gap_s']=(t[v+'_A2']-t[v+'_RA'])*60
        t['change_s']=t.v04_gap_s-t.v03_gap_s
        pair.append(t.reset_index());changes.append(dict(n=j,**compare(t.change_s)))
    s=pd.DataFrame(result);s.to_csv('summary.csv',index=False)
    pd.concat(pair,ignore_index=True).to_csv('paired.csv',index=False)
    print(s[s.n.isin([32,64])].round(4).to_string(index=False))
    c=pd.DataFrame(changes);c.to_csv('change.csv',index=False);print(c.round(4).to_string(index=False))
    print(pd.crosstab([df[df.n==64].version,df[df.n==64].arm],df[df.n==64].layout))
if __name__=='__main__':main()
