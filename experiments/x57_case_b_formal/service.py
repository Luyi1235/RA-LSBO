"""Isolate optimizer state and interpreter. Only the parent may launch physical workers."""
import json
import subprocess
import sys
from contextlib import contextmanager, redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from .model import ARMS, EXTERNAL, DIRECT, Problem, Policy, require


def serve():
    output = sys.stdout
    with redirect_stdout(sys.stderr), TemporaryDirectory(prefix="b-opt-") as tmp:
        init = json.loads(sys.stdin.readline())
        arm = init["arm"]
        p = Problem(init["physical"], Path(tmp)/"unused")
        require(p.schema_id == init["schema_id"], "Optimizer and simulator schemas differ")
        if arm in (DIRECT, *EXTERNAL):
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        if "probe" in init:
            from .check import smoke
            external = arm in EXTERNAL
            arms = EXTERNAL if external else (DIRECT, *ARMS[-2:])
            deps = ("numpy","scipy","torch") + (("scikit-learn",) if external else ("botorch","gpytorch"))
            identity = dict(executable=sys.executable, python=sys.version, versions={k:version(k) for k in deps},
                            proposals=smoke(p,init["probe"],arms))
            if not external:
                identity["zero_feasible"] = smoke(p,init["probe"],(DIRECT,),cold=True)
            print(json.dumps(identity,allow_nan=False), file=output, flush=True)
            return
        # Independent seed state. Each Direct process owns one seed; each external
        # method multiplexes six seeds to limit resident memory on Windows.
        states = {}
        for line in sys.stdin:
            request = json.loads(line)
            seed = request["seed"]
            if seed not in states:
                states[seed] = Policy(p,arm,seed,init["initial"][str(seed)],Path(tmp)/str(seed))
                if init.get("cold_boundary"):
                    from .cold_margin import BoundaryGP
                    require(arm == DIRECT, "Boundary model requires Direct")
                    states[seed].engine.optimizer.cold_margin_factory = BoundaryGP
            state = states[seed]
            if request["previous"] is not None:
                state.tell(request["previous"])
            if not request["ask"]:
                print("null",file=output,flush=True)
                continue
            result = state.ask()
            print(json.dumps(result,allow_nan=False),file=output,flush=True)


@contextmanager
def service(entry, exe, log, init):
    with log.open("ab") as f:
        child = subprocess.Popen([str(exe),"-B","-u",str(entry),"--service"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=f,
                                 encoding="utf-8")
        def send(data):
            child.stdin.write(json.dumps(data,allow_nan=False)+"\n")
            child.stdin.flush()

        def receive():
            line = child.stdout.readline()
            if not line:
                raise RuntimeError(f"Optimizer failed, inspect {log}")
            return json.loads(line)

        def step(seed, row, ask=True):
            send(dict(seed=seed,previous=row,ask=ask))
            return receive()

        try:
            send(init)
            yield receive if "probe" in init else step
        finally:
            child.stdin.close()
            child.stdout.close()
            child.wait()
        require(child.returncode==0, f"Optimizer failed, inspect {log}")
