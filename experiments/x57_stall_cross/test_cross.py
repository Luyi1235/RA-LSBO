"""Archive-free checks. The physical entry point remains Windows-only."""
import os
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if os.name!="nt":
    sys.modules["msvcrt"]=SimpleNamespace()
try:
    from experiments.x57_stall_cross import run as m
finally:
    if os.name!="nt":
        sys.modules.pop("msvcrt")


class TestCross(unittest.TestCase):
    def test_direction_and_fork(self):
        self.assertEqual(m.TOTAL,384)
        self.assertEqual(m.PATHS, {"rd":("residual","direct"), "dr":("direct","residual")})
        rows = [dict(seed=s,arm=a,best_Wh=val,first_target=11 if a[0]=="r" else 14)
                for s in m.base.SEEDS for a,val in dict(rd=40,rr=41,dr=44,dd=42).items()]
        pairs,reports = m.compare(rows)
        self.assertEqual([r["mean_gain_Wh"] for r in reports],[1,2,2,3])
        self.assertEqual([p["earlier_target"] for p in pairs],[0]*12+[3]*12)

    def test_bad_proposal_is_not_dispatched(self):
        obj = object.__new__(m.Campaign)
        obj.problem = SimpleNamespace(space=SimpleNamespace(key=lambda x:"new"),
                                      candidate_class=lambda **kw:kw)
        obj.source = {(1,"residual"):[None]*8+[dict(candidate_id="old",phase="bo")]}
        with patch.object(m.base.Campaign,"evaluate") as dispatch:
            with self.assertRaisesRegex(RuntimeError,"Prefix mismatch"):
                obj.evaluate(1,"rd",9,dict(candidate={},phase="bo"))
            dispatch.assert_not_called()

    def test_no_incomplete_replay(self):
        obj = object.__new__(m.Campaign)
        obj.plan = dict(reused_online=288)
        obj.verified = {}
        with self.assertRaisesRegex(RuntimeError,"Incomplete prefix"):
            obj.certify()

    def test_barrier_requires_full_concurrency(self):
        with self.assertRaisesRegex(ValueError,"12 workers"):
            m.Campaign.extend_plan(dict(workers=6),None)


if __name__=="__main__":
    unittest.main()
