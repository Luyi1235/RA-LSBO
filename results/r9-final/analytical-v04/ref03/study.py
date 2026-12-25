from trial import *
import trial
OLD=CFG['seeds']
NEW=[300007,310019,320009,330017,340007,350003,360007,370003,380041,390001,400009,410009,420001,430007]
def run(job):
    seed,arm,mode=job
    if mode=='paired':
        from paired_pool import paired_pool
        trial.pool=paired_pool
    else:trial.pool=pool
    torch.manual_seed(seed)
    a,ix=init(seed)
    hist=[dict(n=k+1,**call(x),sobol_index=int(ix[k])) for k,x in enumerate(a[:8])]
    rep=StructuredRepresentation(Space(),EncoderSettings(joint_view='latent'),seed)
    with open(ROOT/mode/f'{seed}-{arm}.jsonl','w') as f:
        for r in hist:print(json.dumps(r,allow_nan=False),file=f)
        for n in range(8,64):
            x,info=trial.ask(rep,hist,seed,arm)
            r=dict(n=n+1,**call(x),**info)
            hist.append(r)
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
    print(mode,seed,arm,len(hist),flush=True)
if __name__=='__main__':
    import botorch
    mode=sys.argv[1]
    assert mode in ('base','paired')
    seeds=NEW if mode=='base' else OLD+NEW
    with mp.get_context('fork').Pool(7) as p:p.map(run,[(s,a,mode) for s in seeds for a in ['RA','A2']],chunksize=1)
