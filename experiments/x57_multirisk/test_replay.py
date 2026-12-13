"""Zero-MDA audit on immutable development histories. Run from repo root with -m."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from experiments.x57_stall_validation import replay
from experiments.x57_stall_sensitivity.analyze import SEEDS
from experiments.x57_multirisk.adapter import ARMS, MultiRisk
from ra_lsbo.x57_residual import DryStall, screened


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.p = replay.X57LiveProblem(replay.FROZEN, replay.HERE.parent/"x57_case_c_payload/config.json",
                                      cls.folder/"unused")
        cls.rows = replay.history(replay.INIT, "shared")[:8]+replay.history(replay.PILOT, "response_full")

    def test_guard(self):
        bad = self.rows[17]
        clean = screened(bad)
        self.assertTrue(bad["feedback"]["usable"])
        self.assertFalse(clean["feedback"]["usable"])
        self.assertIsNone(clean["feedback"]["constraints"]["stall_speed"])
        self.assertEqual(clean["feedback"]["objective_Wh"], bad["feedback"]["objective_Wh"])
        self.assertTrue(clean["feedback"]["completion"])
        for i in (16, 18):
            self.assertIs(self.rows[i], screened(self.rows[i]))

    def test_dry_and_gradient(self):
        prior = DryStall(self.p.space)
        old = replay.SEED
        completed = flagged = 0
        try:
            for seed in SEEDS:
                replay.SEED = seed
                rows = replay.history(replay.INIT, "shared")[:8]
                for arm in ("response_full", "response_masked"):
                    rows += replay.history(replay.PILOT, arm)
                rows = [r for r in rows if r["feedback"]["completion"]]
                completed += len(rows)
                flagged += sum(bool(screened(r)["feedback"].get("stall_quarantine")) for r in rows)
                x = torch.tensor(np.array([self.p.space.unit(self.p.candidate_class(**r["candidate"]))
                                           for r in rows]), dtype=torch.double, requires_grad=True)
                y = prior(x)
                u = [r["worker_result"]["metrics"]["simplified_powered_lift"]["dry_stall_constraint"] for r in rows]
                np.testing.assert_allclose(y.detach().numpy(), u, atol=1e-9, rtol=0.)
                dx = torch.autograd.grad(y.sum(), x)[0]
                self.assertTrue(torch.isfinite(dx).all() and (dx[:, 1] < 0).all())
        finally:
            replay.SEED = old
        self.assertEqual((completed, flagged), (602, 1))

    def test_acquisition(self):
        for arm in ARMS:
            a = MultiRisk(self.p, replay.SEED, self.rows[:8], self.folder/arm, arm, set())
            for i in range(9, 34):
                if i in (9, 17, 19, 33):
                    prop = a.suggest(i)["proposal"]
                    audit = prop["risk_audit"]
                    self.assertEqual(audit["unknown_stall_count"], int(i > 18))
                    if i == 9:
                        self.assertIn("cold", audit)
                    else:
                        for stage in ("raw", "final"):
                            self.assertIn("stall_speed", audit[stage]["fitted"])
                            for key in ("log_ei", "completion", "stall_speed", "usable_energy"):
                                self.assertIn(key, audit[stage]["effects"])
                    print("REPLAY_OK", arm, i, flush=True)
                # Teacher forcing only. No claims about outcomes for a new proposal.
                row = screened(self.rows[i-1])
                a.pending = (row["candidate_id"], row["phase"])
                a.tell(dict(row, arm=a.arm))


if __name__ == "__main__":
    unittest.main()
