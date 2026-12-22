"""No physical calls. Exercise the numerical guard, source selection and replay barriers."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import recover320009 as rec


class RecoveryTests(unittest.TestCase):
    def test_zero_only_and_reenable(self):
        import numpy as np
        from .archsbo_kpls import guard_zero_constraints, KPLS
        from sb_arch_opt.algo.arch_sbo.models import MultiSurrogateModel
        template = KPLS(n_comp=1, print_global=False)
        default = template.options["hyper_opt"]
        self.assertNotEqual(default, "NoOp")
        model = MultiSurrogateModel(template)
        guard_zero_constraints(model, ["a", "b", "c"])
        x = np.array([[0., 1.], [1., 0.]])
        y = np.array([[0., 0., 1., 0.], [0., 0., 1., 1.e-16]])
        model.set_training_values(x, y)
        self.assertEqual(model.zero_constraints, ["a"])
        self.assertEqual([m.options["hyper_opt"] for m in model._models],
                         [default, "NoOp", default, default])
        self.assertEqual(template.options["hyper_opt"], default)
        y[1, 1] = -.001
        model.set_training_values(x, y)
        self.assertFalse(model.zero_constraints)
        self.assertTrue(all(m.options["hyper_opt"] == default for m in model._models))

    def test_no_second_claim_and_correct_cpu(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig = root/"caseA"
            folder = orig/"seeds"/str(rec.SEED)
            folder.mkdir(parents=True)
            (folder/"probe.log").write_text("likelihood_eval.py\ncannot reshape array of size 1 into shape (1,33)")
            (orig/"isolated.json").write_text(json.dumps({f"{rec.SEED}/{rec.ARM}": {}}))
            cpus = {f"{c}/{s}": j*20+i for j,c in enumerate("AB") for i,s in enumerate(rec.SEEDS)}
            (root/"affinity.json").write_text(json.dumps(cpus))
            with patch.object(os, "sched_getaffinity", return_value=set(range(40))):
                self.assertEqual(rec.isolated_cpu(root), cpus["A/320009"])
            (orig/"tasks"/str(rec.SEED)/rec.ARM/"009").mkdir(parents=True)
            with self.assertRaises(ValueError):
                rec.isolated_cpu(root)

    def test_merge_sources(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            c = SimpleNamespace(out=folder/"repair", original=folder/"original", p=None,
                                initial={}, old_results={}, plan={"code": "patch", "recovery": {}})
            source = {"code": rec.ORIGINAL}
            with patch.object(rec,"verify_recovery"), patch.object(rec.z,"export") as export:
                with self.assertRaises(ValueError):
                    rec.merge(c, source, 16)
                export.assert_not_called()
                for s in rec.SEEDS:
                    if s == rec.SEED:
                        continue
                    for i in range(9,17):
                        f = c.original/"tasks"/str(s)/rec.ARM/f"{i:03d}"/"row.json"
                        f.parent.mkdir(parents=True)
                        f.touch()
                rec.merge(c, source, 16)
                select = export.call_args.kwargs["source_for"]
                for s in rec.SEEDS:
                    self.assertEqual(select(s), (c.out,c.plan) if s == rec.SEED else (c.original,source))
