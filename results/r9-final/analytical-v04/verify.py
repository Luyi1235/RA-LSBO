from prior import *
import hashlib
def evaluate_pack(arg):
    ver,arm,seed=arg
    directory=ROOT if ver=='v04' else ROOT/'ref03'
    h=[json.loads(l) for l in (directory/'logs'/f'{seed}-{arm}.jsonl').read_text().splitlines()]
    assert len(h)==64
    records=[]
    for f in model.FAMILIES:
        items=[r for r in h if r['family']==f]
        if not items:continue
        u=np.array([r['x'][:15] for r in items])
        a=model.batch(u,f) if ver=='v04' else alt('base',u,f)
        for r,z in zip(items,a):
            assert model.FAMILIES[int(r['x'][-1]*5)]==f
            assert z[0]>0 and model.CODES[z[0]]==r['status'] and int(z[1])==r['n_stages']
            st=z[20:].reshape(10,6)[:int(z[1])]
            assert np.array_equal(st[:,1]/3600,r['hours_elapsed'])
            assert np.array_equal(np.diff(np.r_[0,st[:,2]]),r['energy_increments_kwh'])
            assert np.all(np.diff(st[:,1])>0) and np.all(np.diff(st[:,2])>=0)
            assert r['observed_kwh']==st[-1,2]
            assert r['complete']==(z[0]>=2) and r['feasible']==(z[0]==3)
            if r['complete']:assert r['minutes']==z[3] and r['final_kwh']==z[4]
            else:assert r['margin_upper_kwh']==47-st[-1,2] and np.isnan(z[3]) and np.isnan(z[4])
            if ver=='v04':
                assert z[9]<=241 and z[9]<z[17]<=448 and abs(z[16]-1.3225)<1e-5
            records.append(dict(version=ver,arm=arm,seed=seed,n=r['n'],roll=z[9],obstacle=z[17],status=r['status'],liftoff=z[10],level=z[1],refine=z[15]))
    ok=[r for r in h if r['feasible']]
    fin=None
    if ok and ver=='v04':
        r=min(ok,key=lambda o:o['minutes'])
        u=np.array([r['x'][:15]])
        libfine=ct.CDLL(str(ROOT/'fine.so'))
        fn=libfine.simulate;fn.argtypes=model.sim.argtypes;fn.restype=None
        b=np.full((1,80),np.nan)
        fn(u,1,model.FAMILIES.index(r['family']),b,0,0,15.625,.025)
        z=b[0]
        fin=dict(seed=seed,arm=arm,code=z[0],time=z[3],energy=z[4],roll=z[9],obstacle=z[17],dt_s=60*(z[3]-r['minutes']),de_wh=1000*(z[4]-r['final_kwh']))
    return records,fin
def main():
    jobs=[]
    for ver,root in [('v03',ROOT/'ref03'),('v04',ROOT)]:
        r=json.loads((root/'initial.json').read_text())
        assert list(map(int,r.keys()))==list(range(530001,530021))
        for k,x in r.items():
            s=int(k)
            a=qmc.Sobol(16,scramble=True,seed=s).random_base2(9)
            if ver=='v04':assert np.array_equal(np.flatnonzero(screen(a))[:64]+1,x['index'])
            else:
                check=ct.CDLL(str(root/'screen.so')).screen;check.argtypes=lib.screen.argtypes;check.restype=None
                ok=np.zeros(len(a),np.int32)
                check(a[:,:15].copy(),len(a),tags(a)[:,-1].copy(),ok)
                assert np.array_equal(np.flatnonzero(ok)[:64]+1,x['index'])
            assert np.array_equal(a[np.array(x['index'])-1],x['x'])
            for arm in (['RA','A2'] if ver=='v03' else ['RA','A1','A2','A3','Sobol']):jobs.append((ver,arm,s))
    with Pool(7) as pool: z=pool.map(evaluate_pack,jobs)
    df=pd.DataFrame([r for h,f in z for r in h]);assert len(df)==8960
    df.to_csv('replay.csv.gz',index=False)
    fine=pd.DataFrame([f for h,f in z if f]);fine.to_csv('fine.csv',index=False)
    print('replay OK',len(df),len(fine),'fine',fine.code.value_counts().to_dict())
    print(fine[['dt_s','de_wh']].abs().max())
    d=fine[fine.code==3].pivot(index='seed',columns='arm',values='time')
    print('fine median',d.median())
    print('fine wins',d.gt(d.RA,axis=0).sum())
    print(df[df.version=='v04'].groupby('arm')[['roll','obstacle']].max())
if __name__=='__main__':main()
