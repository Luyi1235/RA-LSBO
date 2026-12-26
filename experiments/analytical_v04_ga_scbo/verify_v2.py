"""Independently check N8, selected designs, TR boundaries and budget before aggregation."""
import json
from statistics import mean, stdev

from policies import GA, SCBO
from bridge import Problem, SEEDS, initial, digest, require, project, MANIFEST
from summary import metrics, read, table


def verify(root, runs, end, arms):
    p = Problem()
    nodes = [n for n in (16,32,48,64) if n<=end]
    out = []
    for arm in arms:
        samples = {n:[] for n in nodes}
        local = 0
        for s in SEEDS:
            d = runs/'receipts'/f'{s}-{arm}'
            start = initial(p,s)
            require(not (d/'pending.json').exists(), 'Unsettled mission')
            require(json.loads((d/'header.json').read_text())['initial']==digest(start), 'N8')
            raw,done = read(d.parent,s,arm,[r['worker_result'] for r in start],MANIFEST,nodes)
            require(done==nodes and len(raw)>=end,'Incomplete trajectory')
            history = {r['candidate_id']:r for r in start}
            radius,success,failure = .5,0,0
            for n in range(9,end+1):
                j = json.loads((d/f'N{n:02d}.json').read_text())
                q,meta = j['point'],j['proposal']
                row = project(p,s,arm,raw[n-1])
                require(row['candidate']==q and digest(q) not in history and meta['method']==arm,'Identity')
                if arm==GA:
                    require(meta['immigrant']==(n%8==0),'Immigrant budget')
                    require((meta['generation'],meta['slot'])==((n-9)//8+1,(n-9)%8+1),'GA batch')
                elif arm==SCBO:
                    prior = [r for r in history.values() if r['feedback']['usable']]
                    c = history[meta['center']]
                    best = min((r['feedback']['optimization_loss'] for r in prior),default=None)
                    if prior:
                        require(c['feedback']['usable'] and c['feedback']['optimization_loss']==best,'Incumbent')
                    v = c['candidate']
                    require(meta['radius']==radius and not meta['global_fallback']
                            and meta['local_count']==meta['candidate_count']==512,'Pool')
                    require(sum(v['discrete'][k]!=val for k,val in q['discrete'].items())<=1,'Hamming')
                    for var in p.continuous:
                        if all(p.active(var,z['discrete']) for z in (q,v)):
                            require(abs(q['continuous'][var.name]-v['continuous'][var.name])<=radius+1e-14,'Box')
                    if raw[n-1]['feasible'] and (best is None or raw[n-1]['minutes'] < best):
                        success,failure = success+1,0
                        if success==3:
                            radius,success = min(1.,1.5*radius),0
                    else:
                        failure,success = failure+1,0
                        if failure==4:
                            radius,failure = max(.05,.5*radius),0
                    local += 1
                history[digest(q)] = row
            for n in nodes:
                samples[n].append(metrics(raw,n))
        for n, group in samples.items():
            times = [r['best_min'] for r in group if r['best_min'] is not None]
            out.append(dict(arm=arm,n=n,solved=len(times),seeds=len(group),
                mean_min=mean(times) if times else None,sd_min=stdev(times) if len(times)>1 else None,
                online_feasible=sum(r['feasible'] for r in group),
                charged=len(group)*(n-8)))
        print(arm,'verified',len(SEEDS)*(end-8),'online receipts, local SCBO selections',local)
    table(runs/'tables'/('mean_sd_'+('_'.join(arms))+'.csv'),out)
