from prior import *
from itertools import combinations
from scipy.stats import spearmanr
def stats():
    s=pd.read_csv('sample.csv.gz')
    print('Fine difference',sum(s.code!=s.high),'max roll and obstacle discrepancies',abs(s.roll-s.high_roll).max(),abs(s.obstacle-s.high_obstacle).max())
    eligible=s[s.code>0]
    print('Overall',len(eligible),(eligible.code==1).mean(),(eligible.code==3).mean())
    p=s.pivot(index='i',columns='layout',values='code')
    v=s[s.layout=='Tip'].set_index('i').v
    cnt=[]
    for a,b in combinations(model.FAMILIES,2):
        z=p[(p[a]>0)&(p[b]>0)][[a,b]].eq(1).astype(float)
        bins=np.floor((v.loc[z.index]-46)/2)
        residual=z-z.groupby(bins).transform('mean')
        cnt.append(dict(first=a,second=b,n=len(z),r=z.corr().iloc[0,1],r_speed=residual.corr().iloc[0,1],discordant=(z[a]!=z[b]).mean()))
    c=pd.DataFrame(cnt);print(c.round(4).to_string(index=False));c.to_csv('correlation.csv',index=False)
    feasible=eligible[eligible.code==3];print('time-energy rank (feasible)',spearmanr(feasible.t,feasible.E).statistic)
    print('matched common eligible',len(p[(p>0).all(axis=1)]))
    print('stops',eligible[eligible.code==1].stage.value_counts().to_dict())
    x=qmc.Sobol(15,scramble=True,seed=641731).random_base2(12)
    summary=[];deltas=[]
    for label in model.FAMILIES:
        g=s[s.layout==label].sort_values('i')
        good=g[g.code>0]
        off=alt('open',x,label,1)[:,9]
        ok=np.isfinite(off)&np.isfinite(g.roll.values)
        delta=off[ok]-g.roll.values[ok]
        summary.append(dict(layout=label,roll_n=ok.sum(),median_roll=g.roll.median(),median_liftoff=g.liftoff.median(),
                no_blowing_roll_delta=np.median(delta),roll_rejected=sum(g.code==-4),obs_rejected=sum(g.code==-11),
                accepted=len(good),stops=sum(good.code==1),feasible=sum(good.code==3),end_over=sum(good.code==2),
                risk_rate=(good.code==1).mean(),pass_rate=(good.code==3).mean()))
        pick=g[(g.v<71)&(g.code>0)]
        y=x[pick.i].copy();y[:,10]+=5/30
        new=model.batch(y,label)
        d=pd.DataFrame(dict(layout=label,i=pick.i.values,v=pick.v.values,before=pick.code.values,after=new[:,0],dt=60*(new[:,3]-pick.t.values),de=new[:,4]-pick.E.values))
        deltas.append(d)
    a=pd.DataFrame(summary);print(a.round(4).to_string(index=False));a.to_csv('layout_stats.csv',index=False)
    d=pd.concat(deltas);d.to_csv('speed_change.csv',index=False)
    d=d[d.after>0];q=d[(d.before==3)&(d.after==3)]
    print('speed +5',len(d),(d.before==1).mean(),(d.after==1).mean(),'both feasible',len(q),q.dt.median(),q.de.median(),((q.dt<0)&(q.de>0)).mean())
    for lab in ('v03','v03_241','open','roll_only','both'):
        t=pd.read_csv('grid.csv');t=t[(t['mode']==lab)&(t.n>0)]
        counts=t.groupby('i').size()
        w=t.loc[t.groupby('i').time.idxmin()]
        print(lab,'multiple winners',w[w.i.isin(counts[counts>=2].index)].layout.value_counts().to_dict())
if __name__=='__main__':stats()
