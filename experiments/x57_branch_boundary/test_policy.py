import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.special import log_ndtr
from ra_lsbo.x57_branch_boundary import bisect, opportunity, transfer


class Space:
    def mask(self,d):
        return np.array(d)
    def unit(self,c):
        return np.array(c.x)
    def from_unit(self,x,d):
        return SimpleNamespace(x=x,discrete=d)


class Tests(unittest.TestCase):
    def test_boundary(self):
        z = np.array([-1.000001,-1.,0.,10.])
        rest = np.log([200.,12.,8.,1.])
        s = opportunity(rest+log_ndtr(z),z)
        self.assertTrue(np.isneginf(s[0]))
        np.testing.assert_allclose(s[1:],rest[1:])
        self.assertEqual(int(s.argmax()),1)
        self.assertNotEqual(int(s.argmax()),int((rest+log_ndtr(z)).argmax()))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            opportunity(np.array([0.]),np.array([np.nan]))

    def test_common_active_only(self):
        space = Space()
        base = space.from_unit([0.,.2,.3],[1,1,0])
        donor = space.from_unit([1.,.8,.9],[1,0,1])
        p = transfer(space,base,donor)
        np.testing.assert_allclose(p.x,[1.,.2,.3])
        self.assertEqual(p.discrete,base.discrete)

    def test_crossing(self):
        s = Space()
        a,b = bisect(s,[(s.from_unit([0.],[1]),s.from_unit([1.],[1]))],
                     lambda pts: [.41-p.x[0] for p in pts])
        self.assertLessEqual(a.x[0],.41)
        self.assertGreater(b.x[0],.41)
        self.assertLessEqual(b.x[0]-a.x[0],1/32)

    def test_historical_splits(self):
        from .heldout import report
        folder = Path(__file__).parent/'evidence'
        with gzip.open(folder/'decisions.json.gz') as f:
            rows = json.load(f)
        self.assertEqual(len({(r['risk_model'],r['history'],r['seed'],r['prefix'],r['donor'])
                              for r in rows if r['seed']!=r['donor']}),360)
        self.assertEqual(report(rows),json.loads((folder/'heldout.json').read_bytes())['summary'])

    def test_same_search(self):
        rows = json.loads((Path(__file__).parent/'evidence/selection_check.json').read_bytes())['checks']
        for j in (1,2):
            a,b = rows[j],rows[j+3]
            self.assertEqual(a['profile']['starts'],b['profile']['starts'])
            self.assertNotEqual(a['selected']['candidate_id'],b['selected']['candidate_id'])
            self.assertGreaterEqual(a['selected']['z'],-1.)
            if b['selected']['z'] >= -1.:
                self.assertGreaterEqual(a['selected']['log_without_stall'],b['selected']['log_without_stall'])
            self.assertLessEqual(a['selected']['log_joint'],b['selected']['log_joint'])
