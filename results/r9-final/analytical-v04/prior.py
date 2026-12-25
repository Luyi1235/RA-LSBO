"""Independent paired physics data. No optimizer imports."""
from domain import *
from multiprocessing import Pool
import pandas as pd
import subprocess as sp
def compile_variants():
    for name in ['base','open','fine']:
        args={'base':[],'open':['-DROLL_LIMIT=500.','-DOBSTACLE_LIMIT=1e8'],'fine':['-DGROUND_REFINE=8']}[name]
        sp.run(['g++','-std=c++17','-O3','-shared','-fPIC',*args,'reference/engine.cpp' if name=='base' else 'frozen/engine.cpp','-o',name+'.so'],check=True)
def alt(name,u,f,flags=0):
    fun=ct.CDLL(str(ROOT/(name+'.so'))).simulate
    fun.argtypes=model.sim.argtypes;fun.restype=None
    a=np.full((len(u),80),np.nan)
    fun(np.ascontiguousarray(u),len(u),model.FAMILIES.index(f),a,0,flags|128,125.,.025)
    return a
def varied(job):
    name,f,ix,u=job
    if name=='sample':
        a=model.batch(u,f)
        b=alt('fine',u,f)
        assert not np.isin(a[:,0],[-10,-9,-8,-7,0]).any()
        assert (a[a[:,0]==1,3:5].shape[0]==np.isnan(a[a[:,0]==1,3]).sum())
        good=a[:,0]>0
        assert np.all(a[good,9]<=241.) and np.all(a[good,17]<=448.)
        assert np.all(a[good,17]>a[good,9])
        assert np.array_equal(good,screen(np.c_[u,np.full(len(u),(model.FAMILIES.index(f)+.5)/5)]))
        return pd.DataFrame(dict(i=ix,layout=f,code=a[:,0].astype(int),v=46+30*u[:,10],roll=a[:,9],obstacle=a[:,17],t=a[:,3],E=a[:,4],stage=a[:,1],cover=a[:,6],mass=a[:,5],high=b[:,0],high_roll=b[:,9],high_obstacle=b[:,17],high_t=b[:,3],liftoff=a[:,10],flap=(3*u[:,13]).astype(int)))
    speeds=np.arange(46.,76.,.5)
    x=np.repeat(u,len(speeds),axis=0);x[:,10]=np.tile((speeds-46)/30,len(u))
    a=alt(name,x,f) if name!='main' else model.batch(x,f)
    masks={'v03':a[:,0]==3,'v03_241':(a[:,0]==3)&(a[:,9]<=241.)} if name=='base' else {name:a[:,0]==3}
    if name=='open':masks.update({'roll_only':(a[:,0]==3)&(a[:,9]<=241.),'both':(a[:,0]==3)&(a[:,9]<=241.)&(a[:,17]<=448.)})
    rows=[]
    for m,mask in masks.items():
        t=np.where(mask,a[:,3],np.inf).reshape(len(u),-1)
        for j,k in enumerate(t.argmin(axis=1)):
            ok=np.isfinite(t[j,k])
            rows.append(dict(mode=m,i=ix[j],layout=f,n=int(mask.reshape(len(u),-1)[j].sum()),time=t[j,k] if ok else np.nan,v=speeds[k] if ok else np.nan))
    return pd.DataFrame(rows)
def jobs(names,u,block):
    return [(m,f,np.arange(i,i+block),u[i:i+block]) for m in names for i in range(0,len(u),block) for f in model.FAMILIES]
def main():
    compile_variants()
    u=qmc.Sobol(15,scramble=True,seed=913702).random_base2(9)
    x=qmc.Sobol(15,scramble=True,seed=641731).random_base2(12)
    with Pool(8) as p:
        grid=pd.concat(p.imap_unordered(varied,jobs(['open','base'],u,8))).sort_values(['mode','i','layout']).reset_index(drop=True)
        grid.to_csv('grid.csv',index=False)
        rows=[]
        for label,z in grid.groupby('mode'):
            v=z[z.n>0]
            w=v.loc[v.groupby('i').time.idxmin()]
            ct=w.layout.value_counts()
            rows.append(dict(mode=label,valid=len(w),multiple=(v.groupby('i').size()>=2).sum(),**{f:int(ct.get(f,0)) for f in model.FAMILIES}))
        r=pd.DataFrame(rows);print(r.to_string(index=False),flush=True);r.to_csv('competition.csv',index=False)
        s=pd.concat(p.imap_unordered(varied,jobs(['sample'],x,128))).sort_values(['i','layout'])
        s.to_csv('sample.csv.gz',index=False)
        print(pd.crosstab(s.layout,s.code),flush=True)
        print('ground grid discrepancies',sum(s.code!=s.high),flush=True)
if __name__=='__main__': main()
