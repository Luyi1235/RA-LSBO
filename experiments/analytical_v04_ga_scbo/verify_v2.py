"""Independently check N8, selected designs, GA slots and budget before aggregation."""
import json
from statistics import mean, stdev

from policies import GA
from bridge import Problem, SEEDS, initial, digest, require, project, MANIFEST
from summary import metrics, read, table


def verify(root, runs, end, arms):
    p = Problem()
    nodes = [n for n in (16,32,48,64) if n<=end]
    out = []
    for arm in arms:
        samples = {n:[] for n in nodes}
        require(arm==GA, "GA only")
        for s in SEEDS:
            d = runs/'receipts'/f'{s}-{arm}'
            start = initial(p,s)
            require(not (d/'pending.json').exists(), 'Unsettled mission')
            require(json.loads((d/'header.json').read_text())['initial']==digest(start), 'N8')
            raw,done = read(d.parent,s,arm,[r['worker_result'] for r in start],MANIFEST,nodes)
            require(done==nodes and len(raw)>=end,'Incomplete trajectory')
            history = {r['candidate_id']:r for r in start}
            for n in range(9,end+1):
                j = json.loads((d/f'N{n:02d}.json').read_text())
                q,meta = j['point'],j['proposal']
                row = project(p,s,arm,raw[n-1])
                require(row['candidate']==q and digest(q) not in history and meta['method']==arm,'Identity')
                if arm==GA:
                    require(meta['pm_eta']==5.0, 'Unexpected polynomial mutation index')
                    require(meta['immigrant']==(n%8==0),'Immigrant budget')
                    require((meta['generation'],meta['slot'])==((n-9)//8+1,(n-9)%8+1),'GA batch')
                history[digest(q)] = row
            for n in nodes:
                samples[n].append(metrics(raw,n))
        for n, group in samples.items():
            times = [r['best_min'] for r in group if r['best_min'] is not None]
            out.append(dict(arm=arm,n=n,solved=len(times),seeds=len(group),
                mean_min=mean(times) if times else None,sd_min=stdev(times) if len(times)>1 else None,
                online_feasible=sum(r['feasible'] for r in group),
                charged=len(group)*(n-8)))
        print(arm,'verified',len(SEEDS)*(end-8),'online GA receipts')
    table(runs/'tables'/('mean_sd_'+('_'.join(arms))+'.csv'),out)
