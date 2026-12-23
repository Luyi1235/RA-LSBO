"""No solver calls. Boundaries, read-only prefix, stop on divergence and merge provenance."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import recover_midrun as m


class Tests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual([m.count(i) for i in m.NODES], [0, 24, 56, 88])

    def test_discontinuous_or_ambiguous_suffix(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            slot = root/"130363"/m.ARM/"025"
            slot.mkdir(parents=True)
            m.check_suffix(root, 130363)
            (slot/"solver.log").touch()
            with self.assertRaises(ValueError):
                m.check_suffix(root, 130363)
            (slot/"row.json").touch()
            (slot.parent/"027").mkdir()
            with self.assertRaises(ValueError):
                m.check_suffix(root, 130363)

    def test_guarded_prefix_and_cut(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            s = 380041
            c = m.Recovery.__new__(m.Recovery)
            c.p = SimpleNamespace(case="A", candidate_class=lambda **x: x,
                                  space=SimpleNamespace(key=lambda obj: "id"))
            c.original = c.out = root
            c.check_only = True
            c.saved = {s: {16: "row"}}
            key = f"{s}/{m.ARM}"
            (root/"isolated.json").write_text(json.dumps({key: {"message": "Optimizer exited at N17."}}))
            (root/f"{s}-{m.ARM}.log").write_text(
                "likelihood_eval.py\ncannot reshape array of size 1 into shape (1,33)\n")
            f = root/"tasks"/key
            for i in range(9,17):
                (f/f"{i:03d}").mkdir(parents=True)
            (f/"016/selection.json").write_text('{"candidate": {}, "proposal": {"native_asks": 3}}')
            pick = dict(candidate={}, proposal=dict(zero_constraints=[], native_asks=3))
            self.assertEqual(c.evaluate(s, m.ARM, 16, pick), "row")
            pick["proposal"]["native_asks"] = 2
            with self.assertRaises(ValueError):
                c.evaluate(s, m.ARM, 16, pick)
            q = dict(n_complete=2, kpls_components=1, zero_constraints=[m.prior.COLUMN],
                     native_surrogate_trained=True, charged_before=16, native_asks=1,
                     precheck_rejections=[], from_native_population=False,
                     random_fallback=False, fallback=None)
            new = dict(phase=m.ARM, candidate={}, proposal=q)
            with patch.object(m.z.Campaign, "evaluate", side_effect=AssertionError) as solver:
                with self.assertRaises(m.Checked):
                    c.evaluate(s, m.ARM, 17, new)
                self.assertFalse((f/"017").exists())
                q["zero_constraints"] = []
                with self.assertRaises(ValueError):
                    c.evaluate(s, m.ARM, 17, new)
                solver.assert_not_called()
            c.check_only = False
            q["zero_constraints"] = [m.prior.COLUMN]
            with patch.object(m.z.Campaign, "evaluate", return_value="new") as solver:
                self.assertEqual(c.evaluate(s, m.ARM, 17, new), "new")
                solver.assert_called_once()
                (f/"017").mkdir()
                with self.assertRaises(ValueError):
                    c.evaluate(s, m.ARM, 17, new)
                solver.assert_called_once()

    def test_merge_routes_per_evaluation(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            c = SimpleNamespace(out=root/"new/caseA", original=root/"old/caseA", source={},
                                initial={}, old_results={}, verify=lambda s,end:None, p=None,
                                plan={"recovery": {}})
            old = root/(m.PREFIX+"-recover-A320009")/"caseA"
            old.mkdir(parents=True)
            c.out.mkdir(parents=True)
            oldplan = dict(code=m.PRIOR, workers=1, seeds=[m.prior.SEED], expected_calls=56,
                           new_arms={str(m.prior.SEED): [m.ARM]}, recovery={},
                           calls_by_checkpoint={str(k): k-8 for k in m.NODES})
            (old/"plan.json").write_text(json.dumps(oldplan))
            for s in m.z.SEEDS:
                if s in m.LAST:
                    continue
                folder = old if s == m.prior.SEED else c.original
                for i in range(9,33):
                    slot = folder/"tasks"/str(s)/m.ARM/f"{i:03d}"
                    slot.mkdir(parents=True)
                    (slot/"row.json").touch()
                    if s == m.prior.SEED and i == 9:
                        (slot/"selection.json").write_text('{}')
            with patch.object(m.z, "export") as export, patch.object(m, "validate_first"):
                m.merge(c,32)
                self.assertEqual(export.call_count, 2)
                route = export.call_args.kwargs["source_at"]
                for s,last in m.LAST.items():
                    self.assertEqual(route(s,last), (c.original, c.source))
                    self.assertEqual(route(s,last+1), (c.out, c.plan))
                self.assertEqual(route(320009,9), (old, oldplan))
                self.assertEqual(route(104729,32), (c.original, c.source))
