"""No mission calls. Synthetic responses only for replay and interruption tests."""
from tempfile import TemporaryDirectory
from pathlib import Path
import os
import json
from bridge import Problem, SEEDS, ROOT, initial, require, model
from screened import SCREENED_METHODS, record_from_row
from cbo_interface import observation, encode, decode, choose
from worker import simulate


def test():
    p = Problem()
    arms = (*SCREENED_METHODS, "mixed_variable_ga", "random_search")
    with TemporaryDirectory() as temp:
        root = Path(temp)
        os.environ["V04_CODE"]="synthetic-test"
        for seed in SEEDS:
            rows = initial(p,seed)
            for row in rows:
                x = row["candidate"]
                require(decode(p, encode(p,x)).to_dict()==x, "Codec")
                y = observation(p,row)
                rec = record_from_row(p,row)
                require(y["violation_only"]==[not row["feedback"]["completion"]]
                        and rec.usable_feasible==(y["loss"] is not None), "Evidence")
            for arm in arms:
                result = simulate(seed,arm,root,True,16,None)
                require(result["proposals"]==(8 if arm=="mixed_variable_ga" else 1),"Batch")
            print(seed, "N8 and unpaid proposals OK",flush=True)
        rows = initial(p,530011)
        def duplicate(*args):
            return dict(u=encode(p,rows[0]["candidate"]),internal_random=False)
        rejected = choose(p,530011,"cbob",rows,duplicate)["proposal"]
        require(rejected["native_asks"]==100 and rejected["fallback_reason"]=="native_limit","Retry")
        for arm in arms:
            calls = []
            def mock(x):
                calls.append(x)
                raw = dict(rows[len(calls)%8]["worker_result"])
                raw.pop("n")
                raw.pop("sobol_index")
                raw.update(x=x.tolist(),family=model.FAMILIES[int(5*x[-1])])
                return raw
            simulate(530011,arm,root,False,16,mock)
            simulate(530011,arm,root,False,16,None)
            simulate(530011,arm,root,False,32,mock)
            require(len(calls)==24,"Rebilled")
            folder = root/f"530011-{arm}"
            (folder/"pending.json").write_text("{}")
            try:
                simulate(530011,arm,root,False,48,None)
            except ValueError as exc:
                require("Unresolved dispatch" in str(exc),"Unexpected failure")
            else:
                raise AssertionError("Pending dispatch ignored")
        print("Synthetic replay, pending dispatch, fallback and all N8 checks passed")


if __name__ == "__main__":
    test()
