"""Usage: python tests/check_steps.py FROZEN_ROOT V3_RUNS V4_RUNS"""
from pathlib import Path
import sys
import json
import csv
import numpy as np

root, v3, v4 = map(Path, sys.argv[1:])
dims = [0,1,2,3,4,5,9,10,11]
distances = {k:[[] for _ in range(7)] for k in (3,4)}
for s in range(530001,530021):
    start = [json.loads(x)['x'] for x in (root/f'logs/{s}-RA.jsonl').read_text().splitlines()[:8]]
    entrants = {}
    for version, base in ((3,v3),(4,v4)):
        path = base/'receipts'/f'{s}-ga_sbx_ri_v{version}'
        population = list(start)
        entrants[version] = []
        for g in range(7):
            xs = []
            for n in range(9+8*g,17+8*g):
                item = json.loads((path/f'N{n:02d}.json').read_text())
                if item['proposal']['immigrant'] != (n%8==0) or item['seed'] != s or item['n'] != n:
                    raise ValueError('GA slot mismatch')
                xs.append(item['raw']['x'])
                if n%8==0:
                    entrants[version].append(item['raw'])
            history = np.array(population)[:,dims]
            children = np.array(xs[:7])[:,dims]
            d = np.linalg.norm(children[:,None]-history[None,:],axis=2)
            distances[version][g].extend(d.min(axis=1))
            population.extend(xs)
    if entrants[3] != entrants[4]:
        raise ValueError(f'Immigrant or evaluation mismatch for {s}')
out = csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['generation','children_per_method','identical_immigrants','median_distance_v3','median_distance_v4'])
for i in range(7):
    out.writerow([i+1,len(distances[4][i]),20,np.median(distances[3][i]),np.median(distances[4][i])])
