"""Two analytical-only sensitivity arms. No mission-specific scores or priors."""
from pathlib import Path
import sys

import numpy as np
from scipy.stats import qmc
from pymoo.operators.crossover.sbx import cross_sbx
from pymoo.operators.mutation.pm import mut_pm

BASE = Path(__file__).resolve().parent.parent / 'analytical_v04_external'
sys.path.insert(0, str(BASE))
from bridge import Candidate, digest, require, violations
from baselines import rank, build
from screened import Screened
from methods import ExternalOptimizer

GA = 'ga_sbx_ri_v4'
PM_ETA = 5.0
SCBO = 'scbo_local_v3'


class Genetic:
    """One isolated process per seed, including pymoo's legacy NumPy stream."""
    def __init__(self, problem, seed, rows):
        self.p = problem
        self.pop = list(rows)
        require(len(rows) == 8, 'GA requires the shared N8')
        self.seen = {r['candidate_id'] for r in rows}
        self.rng = np.random.default_rng([seed, 2202])
        np.random.seed(np.random.SeedSequence([seed, 2202, 1]).generate_state(1)[0])
        self.generation = 0
        self.immigrants = np.random.default_rng([seed, 2202, 2])

    @staticmethod
    def fitness(row):
        # Preserve v1 information. Candidate hashes have no selection value.
        return rank(row)[:-1]

    def tournament(self, indices):
        pair = self.rng.choice(indices, size=2, replace=False)
        return min(pair, key=lambda i: self.fitness(self.pop[i]))

    def offspring(self):
        p, rng = self.p, self.rng
        i = self.tournament(range(8))
        j = self.tournament([k for k in range(8) if k != i])
        parents = [Candidate(**self.pop[k]['candidate']) for k in (i, j)]
        ds = {}
        for var in p.discrete:
            levels = var.values if rng.random() < .2 else [c.discrete[var.name] for c in parents]
            ds[var.name] = levels[rng.integers(len(levels))]
        active = [k for k,v in enumerate(p.continuous) if p.active(v, ds)]
        x = np.array([[c.continuous[p.continuous[k].name] if p.active(p.continuous[k], c.discrete)
                       else np.nan for k in active] for c in parents])
        for col in x.T:
            if np.isnan(col).all():
                col[:] = rng.random()
            elif np.isnan(col).any():
                col[:] = np.nanmax(col)
        d = len(active)
        lo, hi = np.zeros(d), np.ones(d)
        if rng.random() < .9:
            x = cross_sbx(x[:,None,:], lo, hi, np.array([[15.]]),
                          np.array([[.5]]), np.array([[.5]]))[:,0,:]
        child = mut_pm(x[[rng.integers(2)]], lo, hi, np.array([PM_ETA]),
                       np.array([1./d]), at_least_once=False)[0]
        u = np.full(12, .5)
        u[active] = child
        return p.from_unit(u, ds).to_dict()

    def ask(self):
        self.generation += 1
        batch = []
        for slot in range(1, 9):
            dup = reject = 0
            for _ in range(10000):
                c = (build(self.p, self.immigrants).to_dict() if slot == 8
                     else self.offspring())
                key = digest(c)
                if key in self.seen:
                    dup += 1
                elif violations(self.p.precheck(c)):
                    reject += 1
                else:
                    self.seen.add(key)
                    batch.append(dict(candidate=c, proposal=dict(method=GA,
                        pm_eta=PM_ETA, generation=self.generation, slot=slot, immigrant=slot==8, duplicates=dup, rejected=reject)))
                    break
            else:
                raise RuntimeError('GA proposal supply exhausted')
        return batch

    def tell(self, rows):
        require(len(rows) == 8, 'GA must settle a complete batch')
        def ordered(seq):
            return sorted(self.rng.permutation(seq).tolist(), key=self.fitness)
        # The last of the eight paid evaluations is a random immigrant.
        self.pop = ordered(ordered(self.pop)[:2] + rows[:7])[:7] + [rows[7]]


class MixedRegion(ExternalOptimizer):
    """A continuous box crossed with one nominal edit, independent of level order."""
    def _center(self, records):
        # Under complete censoring, every observation has the same interval.
        # Draw a fresh tied center reproducibly, including repeated queries
        # to _center during the same ask. Never use unobserved residuals.
        if records and all(r.observation.status == 'hidden_failure' for r in records):
            rng = np.random.default_rng([self.seed, len(records), 3])
            return records[rng.integers(len(records))]
        return super()._center(records)

    def _within_scbo_region(self, center, candidates):
        c = center.candidate
        active = [v for v in self.problem.continuous if self.problem.active(v, c['discrete'])]
        def inside(q):
            return (sum(x != q['discrete'][k] for k,x in c['discrete'].items()) <= 1
                    and all(abs(c['continuous'][v.name]-q['continuous'][v.name]) <= self.radius+1e-14
                            for v in active if self.problem.active(v, q['discrete'])))
        mask = np.array([inside(q) for q in candidates], dtype=bool)
        require(len(mask) == self.pool_size and mask.all(), 'Invalid local pool, no global fallback')
        return mask


class Local(Screened):
    def __init__(self, problem, seed, rows):
        super().__init__(problem, seed, 'scbo_screened_online', rows)
        self.native = MixedRegion(problem, seed, 'scbo_adapted', dict(horizon=64, pool=512))

    def _screened_pool(self):
        p, e = self.problem, self.native
        center = e._center(self.records).candidate
        center_ds = center['discrete']
        base = p.unit(Candidate(**center))
        low = np.maximum(0., base-e.radius)
        high = np.minimum(1., base+e.radius)
        active = np.array([p.active(v, center_ds) for v in p.continuous])
        seed = int(np.random.SeedSequence([self.seed, len(self.online)]).generate_state(1)[0])
        sampler = qmc.Sobol(d=15, scramble=True, seed=seed)
        keys, pool = set(self.seen), []
        failed = duplicates = edits = 0
        for _ in range(30):
            for u in sampler.random(512):
                ds = center_ds.copy()
                if u[12] < e.radius:
                    var = p.discrete[int(u[13]*len(p.discrete))]
                    levels = [v for v in var.values if v != ds[var.name]]
                    ds[var.name] = levels[int(u[14]*len(levels))]
                # Newly active coordinates have no previous continuous value.
                x = np.where(active, low+(high-low)*u[:12], u[:12])
                q = p.from_unit(x, ds).to_dict()
                key = digest(q)
                if key in keys:
                    duplicates += 1
                elif violations(p.precheck(q)):
                    failed += 1
                else:
                    keys.add(key)
                    pool.append(q)
                    edits += int(ds != center_ds)
                if len(pool) == self.pool_size:
                    self.audit = dict(center=digest(center), local_count=len(pool),
                                      nominal_neighbors=edits, duplicates=duplicates, global_fallback=False)
                    return pool, dict(engineering=failed)
        raise RuntimeError('SCBO local supply exhausted, no off-region replacement')

    def ask(self):
        item = super().ask()
        item['proposal'].update(self.audit, method=SCBO,
            adaptation='Local Sobol, Hamming <= 1, shared active box, v1 Bernoulli constraint sampler')
        return [item]

    def tell(self, rows):
        require(len(rows)==1, 'SCBO is sequential')
        super().tell(rows[0])
