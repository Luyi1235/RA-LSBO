import unittest

import numpy as np
from scipy.special import ndtr
from ra_lsbo.x57_lookahead import values, ei, nodes, split_nodes
from experiments.x57_lookahead.paired import second


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.args = (np.array([-.5, .2, .1]), np.eye(3), 0., np.array([0., .05, -.2]),
                     np.array([[1., .9, -.6],[.9, 1., -.4],[-.6, -.4, 1.]]), np.ones(3), np.ones(3))

    def test_no_self_reassessment(self):
        a = self.args
        now, nxt = values(a[0][:2], a[1][:2,:2], 0., a[3][:2], a[4][:2,:2], a[5][:2], a[6][:2])
        np.testing.assert_allclose(nxt[0],nxt[1],atol=1.e-12)
        np.testing.assert_allclose(now,ei(a[0][:2],1.)*ndtr(-a[3][:2]))

    def test_no_observation(self):
        a = self.args
        now, nxt = values(*a[:5],np.array([0.,1.,1.]),a[6])
        self.assertEqual(now[0],0.)
        np.testing.assert_allclose(nxt[:,0],max(now[1:]))
        self.assertEqual(second(a,0,None,None,False)[0],second(a,0,None,None,False)[1])

    def test_positive_value_and_symmetry(self):
        a = self.args
        now, nxt = values(*a)
        self.assertGreater(nxt[0,0]-nxt[1,0],.04)
        self.assertTrue((nxt[0]>=nxt[1]-1.e-12).all())
        perm = [2,0,1]
        new, changed = values(a[0][perm],a[1][perm][:,perm],0.,a[3][perm],a[4][perm][:,perm],a[5],a[6])
        np.testing.assert_allclose(new,now[perm])
        np.testing.assert_allclose(changed,nxt[:,perm])

    def test_hidden_observation(self):
        low, blind1 = second(self.args,0,-.5,-2.,True)
        high, blind2 = second(self.args,0,-.5,2.,True)
        self.assertNotEqual(low,high)
        self.assertEqual(blind1,blind2)
        self.assertNotIn(0,(low,high,blind1))

    def test_quadrature_extremes(self):
        u,v,_,_ = nodes(12,8)
        cut = np.array([0.,1.e-9,.1,.99,1.])
        z,w = split_nodes(cut,u,v)
        np.testing.assert_allclose(w[:,:12].sum(axis=1),cut,atol=1.e-14)
        np.testing.assert_allclose(w.sum(axis=1),1.)
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_allclose(values(*self.args)[1],values(*self.args,nf=24,ng=16)[1],atol=.001)


if __name__ == "__main__":
    unittest.main()
