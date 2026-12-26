"""Run after building the v0.4 shared objects, without mission dispatch."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
import json
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trial import simulate
from policies import GA, SCBO, Local, Genetic
from bridge import Problem, initial, digest


class Contract(unittest.TestCase):
    def test_ga(self):
        p = Problem()
        rows = initial(p,530007)
        self.assertEqual(len(set(Genetic.fitness(r) for r in rows)),1)
        first = Genetic(p,530007,rows).ask()
        self.assertEqual(first,Genetic(p,530007,rows).ask())
        self.assertEqual([j['proposal']['immigrant'] for j in first], [False]*7+[True])
        keys = {r['candidate_id'] for r in rows}
        for x in first:
            c = x['candidate']
            self.assertEqual(c,p.decode(p.vector(c)))
            self.assertEqual(p.precheck(c)['engineering'],0.)
            self.assertNotIn(digest(c),keys)
            keys.add(digest(c))
        self.assertEqual(len(keys),16)

    def test_tied_center(self):
        p = Problem()
        seed = 530007
        alg = Local(p,seed,initial(p,seed))
        tied = alg.records
        self.assertTrue(all(r.observation.status=='hidden_failure' for r in tied))
        e = alg.native
        self.assertIs(e._center(tied),e._center(tied))
        # All eight observations provide equal constraint evidence.
        centers = [e._center(tied + tied[:i]) for i in range(8)]
        self.assertGreater(len(set(digest(r.candidate) for r in centers)),1)

    def test_tight_region(self):
        p = Problem()
        for seed in (530001,530015):
            alg = Local(p,seed,initial(p,seed))
            e = alg.native
            e.radius = .05
            pool,_ = alg._screened_pool()
            self.assertEqual(len({digest(q) for q in pool}),512)
            center = e._center(alg.records)
            self.assertTrue(e._within_scbo_region(center,pool).all())
            bad = center.candidate.copy()
            bad['discrete'] = dict(bad['discrete'])
            for k in ('section','flap'):
                bad['discrete'][k] = (bad['discrete'][k]+1)%3
            with self.assertRaises(ValueError):
                e._within_scbo_region(center,[bad]+pool[1:])

    def test_pending(self):
        def forbid(_):
            self.fail('Unexpected mission dispatch')
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'V04_CODE':'test'}):
            folder = Path(tmp)
            path = folder/f'530007-{GA}'
            path.mkdir()
            (path/'pending.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Unresolved dispatch'):
                simulate(530007,GA,folder,False,16,forbid)

    def test_replay_if_available(self):
        folder = Path(os.getenv('V04_V3_RUNS','/nonexistent'))/'receipts'
        if not (folder/f'530001-{SCBO}'/'done-16.json').exists():
            self.skipTest('No existing local N16 receipts')
        import shutil
        from launch import checked
        checked()
        for arm in (GA,SCBO):
            with tempfile.TemporaryDirectory() as tmp:
                name = f'530001-{arm}'
                copy = Path(tmp)/name
                shutil.copytree(folder/name,copy)
                for f in copy.glob('N*.json'):
                    if int(f.stem[1:])>16:
                        f.unlink()
                def forbid(_):
                    self.fail('Replay dispatched a new mission')
                r = simulate(530001,arm,Path(tmp),False,16,forbid)
                self.assertEqual(r['last'],json.loads((folder/name/'done-16.json').read_text())['last'])
                f = copy/'N09.json'
                j = json.loads(f.read_text())
                j['seal'] = 'corrupted'
                f.write_text(json.dumps(j))
                with self.assertRaisesRegex(ValueError,'damaged receipt'):
                    simulate(530001,arm,Path(tmp),False,16,forbid)


if __name__=='__main__':
    unittest.main()
