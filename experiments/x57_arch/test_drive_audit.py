"""Checks for the read-only P0.5 preparation. No simulator or torch import."""
import ast
import gzip
import json
from pathlib import Path
import subprocess
from unittest import TestCase

from . import cost, drive_audit as da


class CurrentAudit(TestCase):
    def data(self):
        try:
            return cost.load(Path("D:/RA-LSBO"))
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("Fetch the P0.2 result commit before testing")

    def test_archived_points(self):
        result = da.audit(self.data())
        self.assertEqual((result["observed"], result["new_calls"]), (7,0))
        self.assertFalse(result["motor_thermal_rating_validated"])
        valid = [r for r in result["rows"] if r["observed"]]
        self.assertEqual([r["i"] for r in valid if r["official_usable"]], [7,10])
        self.assertEqual([r["i"] for r in valid if r["grouped"]=="grid_sensitive"], [2])
        self.assertAlmostEqual(result["ranges"]["grouped_aux_I_ratio"]["mean"], .96981854566)
        for r in valid:
            lo,hi = r["der_current_rpm_bracket"]
            self.assertAlmostEqual(lo,.85)
            self.assertAlmostEqual(hi,.875)
            self.assertGreater(r["unused_cap_W"],0)
            self.assertLess(r["common_aux_I_ratio"],r["der_mean_aux_I_ratio"])
            self.assertLess(r["der_mean_aux_I_ratio"],r["grouped_aux_I_ratio"])
        for r in result["rows"]:
            if not r["observed"]:
                self.assertNotIn("grouped_aux_I_ratio",r)
        json.dumps(result, allow_nan=False)

    def test_wrong_input(self):
        with self.assertRaises(ValueError):
            da.audit(b"unknown")
        row = json.loads(gzip.decompress(self.data()).splitlines()[0])
        a = row["worker_result"]["metrics"]["shadow_allocation"]
        a["grids"][1]["grouped"]["terminal_W"] += 1.
        with self.assertRaises(ValueError):
            da.inspect(row)

    def test_reference_and_coverage(self):
        e = dict(components=[dict(tag="lift_prop_0",motor_current_A=14.)])
        ref = {"lift_prop_0":dict(motor_design_current_A=10.)}
        self.assertEqual(da.motor_ratio(e,ref,True),1.4)
        e["components"] *= 2
        with self.assertRaises(ValueError):
            da.motor_ratio(e,ref,True)

    def test_no_extrapolation_or_nonmonotone_inverse(self):
        sample = [(.8,.75),(.9,.99)]
        self.assertIsNone(da.current_bracket(sample,1.))
        self.assertEqual(da.current_bracket(sample,.99),(.9,.9))
        with self.assertRaises(ValueError):
            da.current_bracket(sample+[(.85,.70)],.8)
        with self.assertRaises(ValueError):
            da.current_bracket(sample+[(.85,float("nan"))],.8)

    def test_syntax39(self):
        for name in ("drive_audit.py","test_drive_audit.py"):
            ast.parse(Path(__file__).with_name(name).read_text(), feature_version=(3,9))
