from rapid import *
import botorch
seeds=list(range(530001,530021))
reference=ROOT.name=='ref03'
arms=['RA','A2'] if reference else ['RA','A2','A1','A3','Sobol']
def setup():
    d={}
    for s in seeds:
        x,i=init(s)
        d[str(s)]={'x':x.tolist(),'index':i.tolist()}
    (ROOT/'initial.json').write_text(json.dumps(d,sort_keys=True))
def one(job):
    s,arm=job
    torch.manual_seed(s)
    d=json.loads((ROOT/'initial.json').read_text())[str(s)]
    a,ix=np.array(d['x']),d['index']
    hist=[dict(n=k+1,**call(x),sobol_index=int(ix[k])) for k,x in enumerate(a[:8])]
    rep=StructuredRepresentation(Space(),EncoderSettings(joint_view='latent'),s)
    fn=ROOT/'logs'/f'{s}-{arm}.jsonl'
    with fn.open('w') as f:
        for r in hist:print(json.dumps(r,allow_nan=False),file=f)
        for n in range(8,64):
            x,m=(a[n],dict(sobol_index=int(ix[n]))) if arm=='Sobol' else trial.ask(rep,hist,s,arm)
            r=dict(n=n+1,**call(x),**m)
            hist.append(r)
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
    print(s,arm,'ok',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='setup':setup()
    elif sys.argv[1]=='run':
        validate()
        ep._truncated_moments=moments
        (ROOT/'logs').mkdir(exist_ok=True)
        with mp.get_context('fork').Pool(8) as p:p.map(one,[(s,arm) for s in seeds for arm in arms],chunksize=1)
