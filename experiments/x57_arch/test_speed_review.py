"""No solver calls or training runs."""
import unittest
from .speed_review import ARMS, first_hit, contrast, summarize


class Speed(unittest.TestCase):
    def test_initial_late_and_missing(self):
        t=dict(values=[0.,1.]+[0.]*7+[2.],minutes=[2.]*8+[7.,3.])
        self.assertEqual(first_hit(t,1.),dict(n=2,worker_min_after_initial=0.))
        self.assertEqual(first_hit(t,2.),dict(n=10,worker_min_after_initial=10.))
        self.assertEqual(first_hit(t,2.1),dict(n=None,worker_min_after_initial=None))
        self.assertIsNone(first_hit(dict(values=t["values"]),2.)["worker_min_after_initial"])

    def test_unresolved_is_not_tie(self):
        def hits(seq):
            return [dict(n=n,worker_min_after_initial=None) for n in seq]
        c=contrast(hits([None,None,9,10,14,13]),hits([None,15,None,11,10,13]))
        for name in ("neither","only_control","only_ra","same","earlier","later"):
            self.assertEqual(c[name],1)
        self.assertEqual(c["both_hit"],3)
        self.assertIsNone(c["median_delta_worker_min_both"])

    def test_common_reference_and_shared_starts(self):
        traces={(s,a):dict(values=[0.]*8+[.97]+[0.]*5+[.99,1.],indices=list(range(16)))
                for s in (1,2) for a in ARMS}
        traces[1,ARMS[1]]["values"][-1]=.9999
        r=summarize(traces,1.)
        self.assertEqual(r["targets"][0]["mean_n_if_all"][ARMS[0]],9.)
        self.assertEqual(r["targets"][1]["mean_n_if_all"][ARMS[0]],15.)
        self.assertIsNone(r["targets"][2]["mean_n_if_all"][ARMS[1]])
        self.assertEqual(r["targets"][2]["paired"][ARMS[1]]["only_ra"],1)
        traces[2,ARMS[2]]["indices"][2]=20
        with self.assertRaises(ValueError):
            summarize(traces,1.)

    def test_frozen_target_above_every_score(self):
        traces={(1,a):dict(values=[1.]*16,indices=list(range(16))) for a in ARMS}
        r=summarize(traces,2.)
        self.assertEqual(r["targets"][0]["paired"][ARMS[3]]["neither"],1)
        self.assertIsNone(r["targets"][0]["mean_n_if_all"][ARMS[3]])
