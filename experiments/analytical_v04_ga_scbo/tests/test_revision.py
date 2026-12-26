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
from policies import GA, Genetic, PM_ETA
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

    def test_fixed_change(self):
        p = Problem()
        seed = 530015
        alg = Genetic(p,seed,initial(p,seed))
        self.assertEqual(PM_ETA,5.)
        import policies
        with patch.object(policies,'mut_pm',wraps=policies.mut_pm) as poly:
            batch = alg.ask()
        self.assertGreaterEqual(poly.call_count,7)
        for call in poly.call_args_list:
            x,lo,hi,index,prob = call.args
            self.assertEqual(index[0],5.)
            self.assertEqual(prob[0],1./x.shape[1])
        self.assertEqual(sum(row['proposal']['immigrant'] for row in batch),1)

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
        folder = Path(os.getenv('V04_V4_RUNS','/nonexistent'))/'receipts'
        if not (folder/f'530001-{GA}'/'done-16.json').exists():
            self.skipTest('No existing local N16 receipts')
        import shutil
        from launch import checked
        checked()
        for arm in (GA,):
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
