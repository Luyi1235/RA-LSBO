"""No physical launches. Check archive joins, replay guard and six-trajectory accounting."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import contextmanager
from types import SimpleNamespace
from experiments.x57_case_b_formal import run_six as six
from experiments.x57_case_c_payload.prepare import FROZEN


class Panel(unittest.TestCase):
    def test_joins(self):
        config=six.base.read(six.INPUT/'plan.json')
        p=six.Problem(FROZEN,"unused")
        # Unit test on another OS, only the deployed launcher validates the pinned physical installation.
        p.schema_id,p.contract_id=config["schema_id"],config["contract"]
        cache=six.inputs(p)
        self.assertEqual(sum(map(len,cache.values())),208)
        source={s:list(rows) for s,rows in cache.items()}
        for s,n in six.CACHED.items():
            if n==8:
                source[s].extend(six.load(six.INPUT/"calls_104729_direct.jsonl.gz"))
            elif n==32:
                source[s].extend(six.load(six.INPUT/"calls_104729_direct.jsonl.gz")[24:])
        published=[]
        def publish(folder,plan,files):
            report=six.base.read(folder/"report.json")
            published.append(report["new_calls"])
            self.assertTrue(all(f.is_file() for f in files))
            self.assertEqual(len(report["paired"]),len(published)*4)
        @contextmanager
        def fake_service(entry,exe,log,config):
            self.assertTrue(config["cold_boundary"])
            pos=8
            def step(seed,last,ask=True):
                nonlocal pos
                if not ask:
                    return
                row=source[seed][pos]
                pos+=1
                return dict(candidate=row["candidate"],phase=row["phase"],proposal=row["proposal"])
            yield step
        def simulate(job,seed,arm,pos,proposal):
            row=source[seed][pos-1]
            folder=job.tasks/str(seed)/arm/f"{pos:03d}"
            folder.mkdir(exist_ok=True,parents=True)
            (folder/"started.json").touch()
            job.done.add(str(folder))
            return row
        def verify(folder,p,plan,s,arm,i):
            return source[s][i-1]
        with tempfile.TemporaryDirectory() as d,patch.object(six.runner,"service",fake_service), \
            patch.object(six.runner.Campaign,"evaluate",simulate),patch.object(six.results,"verify",verify), \
            patch.object(six.base,"verify_base"),patch.object(six,"publish",publish):
            out=Path(d)
            plan=dict(code="test",workers=12)
            six.base.write(out/"plan.json",plan)
            job=six.Six(out,plan,p)
            job.execute(cache,False)
            self.assertEqual(published,[16,48,112,176])
            bad=dict(cache[104729][8],phase="invalid")
            with self.assertRaises(ValueError):
                job.evaluate(104729,six.DIRECT,9,bad)

if __name__=="__main__":
    unittest.main()
