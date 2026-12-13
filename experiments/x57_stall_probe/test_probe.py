from types import SimpleNamespace as NS
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from experiments.x57_stall_probe import run
from experiments.x57_case_c_payload.prepare import FROZEN


class Proxy:
    def __init__(self, obj, **kwargs):
        self.obj = obj
        self.__dict__.update(kwargs)
    def __getattr__(self, key):
        return getattr(self.obj, key)


class TestProbe(unittest.TestCase):
    def test_roster(self):
        with TemporaryDirectory() as d:
            p = run.X57LiveProblem(FROZEN, run.CONFIG, Path(d))
            self.assertEqual(len(run.tasks(p)), 3)

    def test_solve(self):
        a = np.diag([1., .001])
        b = np.ones((2, 1))
        r = run.measure(a[None], b[None], np.linalg.solve(a, b)[None])
        self.assertAlmostEqual(r["rcond1"], .001)
        self.assertEqual(r["backward_error"], 0.)

    def test_restore(self):
        module = NS(np=np)
        def native(c, ev, d, s, r):
            self.assertEqual(c.summary.stall_speed, 35)
            n = s["spanwise_panels"]
            for _ in range(2):
                module.np.linalg.solve(np.eye(n), np.ones((n, 1)))
            c.summary.stall_speed = n
            c.summary.cl_max_3d = n + 1
            r["delta_cl"] = n
            if n == 40:
                raise ValueError("probe failure")
        lift = NS(calculate=native)
        c = NS(summary=NS(stall_speed=35, cl_max_3d=2))
        trace, nominal = [], {}
        run.instrument(module, lift, Proxy, trace)
        lift.calculate(c, None, {}, dict(spanwise_panels=48,chordwise_panels=5), nominal)
        self.assertIs(module.np, np)
        self.assertEqual(nominal["delta_cl"], 48)
        self.assertEqual((c.summary.stall_speed, c.summary.cl_max_3d), (48,49))
        self.assertEqual([r["systems"][0]["n"] for r in trace], [48,40,56])
        self.assertIn("probe_error", trace[1])


if __name__ == "__main__":
    unittest.main()
