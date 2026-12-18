from math import sqrt
from unittest import TestCase

from . import lift_audit as audit
from .domain import TIP, DEP, DUAL


class LiftAudit(TestCase):
    def test_gap_from_worst_grid(self):
        s = dict(speed_mps=audit.LIMIT, settings=dict(reference_alpha_deg=8),
                 dry_clmax=2., dry_stall_speed_mps=audit.LIMIT*sqrt(1.1))
        grids = [dict(grid=n, common=dict(available=True, delta_cl=delta, terminal_W=1., aux_W=0.,
                         stall_mps=s["dry_stall_speed_mps"]*sqrt(2/(2+delta))))
                 for n, delta in zip((48, 40, 56), (.22, .15, .17))]
        self.assertAlmostEqual(audit.measure(s, grids, "common")["gap"], .05)
        with self.assertRaises(ValueError):
            audit.measure(s, grids[:2], "common")
        grids[0]["common"]["terminal_W"] = 2.
        with self.assertRaises(ValueError):
            audit.measure(s, grids, "common")

    def test_archived_diagnostics(self):
        stats = audit.audit()
        for f, counts in ((TIP, [30, 30, 32, 50, 53]), (DEP, [55, 56, 56, 56, 56]),
                          (DUAL, [36, 41, 48, 51, 52])):
            self.assertEqual([s["count"] for s in stats["scenarios"][f]], counts)
        self.assertEqual(stats["dual_unlimited_vs_dep_baseline"], dict(pairs=51, wins=0))
        self.assertEqual([s["best_block"] for s in stats["scenarios"][DUAL]], [66, 40, 22, 34, 34])
        self.assertAlmostEqual(stats["paired_speed_reduction_mps"], .39660275)
        pending = {s["block"]: s for s in stats["pending"]}
        self.assertEqual(len(pending), 16)
        self.assertAlmostEqual(pending[40]["gap"], .01280931)
        self.assertGreater(pending[40]["grid_range"], pending[40]["gap"])
