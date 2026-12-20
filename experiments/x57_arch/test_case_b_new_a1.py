"""Offline tests for the archived reference and the six-trajectory supplement."""
from contextlib import contextmanager, redirect_stdout
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from experiments.x57_case_c_payload.prepare import FROZEN
from . import case_b_new_a1 as new, domain, run, test_arch, test_case_b


class NewA1(TestCase):
    def test_training_boundary(self):
        rows = [dict(evaluation=i, charged=True, feedback=dict(completion=i % 2 == 0)) for i in range(1, 10)]
        rows[-1].update(arm=new.COMPLETE, proposal=dict(charged_before=8, training_rows=4,
                        risk_training_rows=4, engineering_energy_fit=dict(n_prefix=0)))
        new.check_learning(rows)
        for k in ("training_rows", "risk_training_rows", "charged_before"):
            with self.assertRaises(ValueError):
                new.check_learning(rows[:-1] + [dict(rows[-1], proposal=dict(rows[-1]["proposal"], **{k: 9}))])

    def test_reference_and_synthetic_resume(self):
        p, plan = new.make_plan(FROZEN, "offline")
        self.assertEqual((plan["workers"], plan["arms"], plan["expected_calls"]), (6, (new.COMPLETE,), 336))
        source = run.base.read(new.ARCHIVE / "plan.json")
        # FROZEN is the repository fixture, distinct from the verified workstation evaluator.
        # Only the offline test substitutes its schema for reading the pinned archive.
        plan["schema_id"] = source["schema_id"]
        with self.assertRaises(ValueError):
            new.read_reference(dict(plan, dispatch_cap_Wh=45000))

        @contextmanager
        def service(entry, exe, log, msg):
            assert msg["arm"] == new.COMPLETE
            assert [r["arm"] for r in msg["initial"]] == ["shared"]*8
            history = list(msg["initial"])
            with test_case_b.proposals(entry, exe, log, msg) as propose:
                def step(seed, prev, ask=True):
                    if prev:
                        history.append(prev)
                    if ask:
                        n = sum(r["feedback"]["completion"] is True for r in history)
                        pick = propose(seed, prev)
                        pick["proposal"].update(training_rows=n, charged_before=len(history),
                            risk_training_rows=n, engineering_energy_fit=dict(n_prefix=0))
                        return pick
                yield step

        def current(row):
            if row["candidate"]["discrete"]["prop_layout"] == domain.DUAL:
                row["worker_result"]["metrics"]["common_powered_lift"] = dict(equivalent_stall_speed_mps=32.)
                return dict(row, low_speed=dict(selected="current"))
            return row

        worker = test_arch.Study.simulated_worker()
        with TemporaryDirectory() as tmp, patch.object(run, "service", service), \
                patch.object(run.base, "evaluate", side_effect=worker) as physical, \
                patch.object(run.current_feedback, "apply", current), redirect_stdout(StringIO()):
            out = Path(tmp)/"supplement"
            for end, summary in ((16, False), (64, False), (64, True)):
                c = new.Supplement(out, plan, p)
                new.server.execute([c], 6, end, summary)
                self.assertEqual(physical.call_count, new.calls(end))
                node = out / f"supplement-n{end}"
                report = run.base.read(node / "report.json")
                self.assertEqual(report["new_calls"], new.calls(end))
                self.assertEqual(len(report["paired"]), new.NODES.index(end)+1)
                for prefix in ("", "raw_"):
                    with (node / (prefix+"four_arm_checkpoints.csv")).open() as f:
                        rows = list(csv.DictReader(f))
                    self.assertEqual({r["arm"] for r in rows}, set(new.server.ABLATION))
                    self.assertEqual(len(rows), 24 * (new.NODES.index(end)+1))
