"""Compare A2 and shared resource forecasts on identical observations at N8."""
from campaign import *
import pandas as pd
from scipy.stats import rankdata
def main():
    ep._truncated_moments=moments
    a=qmc.Sobol(16,scramble=True,seed=710241).random_base2(11)
    a=a[screen(a)]
    obs=[call(q) for q in a]
    y=np.array([r['feasible'] for r in obs],int)
    rows=[];raw=[]
    with open('holdout.jsonl','w') as f:
        for o in obs:print(json.dumps(o,allow_nan=False),file=f)
    for seed in seeds:
        for mode in ['v04']:
            x=np.asarray(json.loads(Path('initial.json').read_text())[str(seed)]['x'][:8])
            hist=[dict(n=i+1,**call(t)) for i,t in enumerate(x)]
            rep=StructuredRepresentation(Space(),EncoderSettings(joint_view='latent'),seed)
            pt,info=trial.ask(rep,hist,seed,'RA')
            X,br=encode(rep,np.vstack([x,a]))
            unseen=~np.isin(br[8:],br[:8])
            pred={'N8_rate':np.full(len(y),np.mean([r['feasible'] for r in hist]))}
            for arm in ('RA','A2'):
                forecast,_=risk(X,br,hist,arm=='A2',seed)
                p=forecast[:,3].exp().numpy()
                if arm=='A2':assert np.all(p[unseen]==.5)
                pred[arm]=p
            raw.append(pd.DataFrame(dict(seed=seed,mode=mode,test_id=np.arange(len(y)),unseen=unseen,y=y,**pred)))
            for arm,p in pred.items():
                for scope,k in [('all',np.ones(len(y),bool)),('unseen',unseen)]:
                    label=y[k];v=p[k];pos=label.sum();neg=len(label)-pos
                    auc=(rankdata(v)[label==1].sum()-pos*(pos+1)/2)/(pos*neg)
                    rows.append(dict(seed=seed,mode=mode,scope=scope,arm=arm,n=len(v),actual=label.mean(),
                                 forecast=v.mean(),brier=((v-label)**2).mean(),auc=auc))
    r=pd.DataFrame(rows)
    r.to_csv('prediction.csv',index=False)
    pd.concat(raw).to_csv('predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(r.groupby(['mode','scope','arm'])[['n','actual','forecast','brier','auc']].mean().round(5).to_string())
if __name__=='__main__':main()
