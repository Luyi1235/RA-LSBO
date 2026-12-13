from pathlib import Path
from unittest import TestCase
import ast
import json
from experiments.x57_risk_transition.compare import summarize
from experiments.x57_risk_transition.bottlenecks import summarize as profile


class Checks(TestCase):
    def test_archived_counts(self):
        result=json.loads(Path(__file__).with_name("report.json").read_text())
        for k,n in [("1-8",48),("9-16",48),("17-32",96),("33-64",192)]:
            v=result[k]["total"]["counts"]
            self.assertEqual(v["n"],n)
            self.assertEqual(v["improved"]+v["blocked_only_by_stall"],v["lower_than_incumbent"])
        self.assertEqual(result["33-64"]["total"]["counts"]["blocked_only_by_stall"],96)

    def test_unknown_not_inferred(self):
        r=dict(seed=1,i=1,completion=None,outcome="engineering_energy_stop",constraints={})
        z=profile([r],{})
        self.assertEqual(z["known_violations"],{"usable_energy":1})
        self.assertNotIn("observed",z)

    def test_one_step(self):
        a=dict(seed=1,i=33,key="a",feasible=False,native=2.,revised=-2.,EI=3.,no_stall=2.5,no_energy=2.,gain=0.,reproduction_error=0.)
        b=dict(a,key="b",feasible=True,native=1.,revised=1.,gain=12.)
        z=summarize([a,b])["33-64"]["total"]
        self.assertEqual(z["native"]["improved"],0)
        self.assertEqual(z["revised"]["better"],1)
        self.assertEqual(z["revised"]["mean_improvement_Wh"],12.)
        with self.assertRaises(AssertionError):
            summarize([a,a])

    def test_py39(self):
        for p in Path(__file__).parent.glob("*.py"):
            ast.parse(p.read_text(),feature_version=9)
