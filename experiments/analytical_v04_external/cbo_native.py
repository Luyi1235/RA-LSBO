"""Isolated upstream optimizers. Input: unit-box coordinates and observed labels only."""
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from time import monotonic

import numpy as np

SOURCES = json.loads(Path(__file__).with_name("cbo_sources.json").read_bytes())
PACKAGES = {"cbob": {"GPy": "1.13.2", "GPyOpt": "1.2.6", "numpy": "1.26.4", "scipy": "1.12.0"},
            "becbo": {"botorch": "0.6.5", "gpytorch": "1.7.0", "torch": "2.7.1+cpu",
                      "numpy": "2.2.6", "scipy": "1.15.3"}}


def stage(arm, src, tmp):
    # Only import the pinned upstream subset. Do not import benchmark suites or other algorithms.
    for path, sha in SOURCES[arm]["files"].items():
        data = (src/path).read_bytes().replace(b"\r\n", b"\n")
        header = ("blob %d\0" % len(data)).encode()
        if hashlib.sha1(header+data).hexdigest() != sha:
            raise ValueError("Upstream source mismatch: "+path)
        dest = tmp/path
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data)
    for d in tmp.rglob("*"):
        if d.is_dir():
            (d/"__init__.py").touch()
    sys.path.insert(0, str(tmp))


def arrays(rows):
    x = np.asarray([r["x"] for r in rows], dtype=float)
    y = np.asarray([r["loss"] for r in rows], dtype=float)
    g = np.asarray([r["g"] for r in rows], dtype=float)
    sign = np.asarray([r["violation_only"] for r in rows], dtype=bool)
    ok = np.isfinite(y)
    if (not ok.any() or not np.isfinite(x).all() or np.any((x<0)|(x>1))
            or g.shape != sign.shape or np.any(sign & np.isfinite(g))
            or not np.array_equal(ok, (g<=0).all(1))):
        raise ValueError("Observation contract mismatch")
    return x, y, g, sign, ok


def cbob_data(rows):
    from benchmark.data_observation import SimEnvironmentMultiConstraints
    x, y, g, sign, ok = arrays(rows)
    dataset = {"OBJECTIVE": (x[ok], y[ok,None])}
    # The published GPy observer supplies both exact and sign-only observation transforms.
    exact = SimEnvironmentMultiConstraints(constraint_num=1, cons_partial=False)
    partial = SimEnvironmentMultiConstraints(constraint_num=1, cons_partial=True)
    for j in range(g.shape[1]):
        known = np.isfinite(g[:,j]) | sign[:,j]
        censored = sign[known,j]
        data = np.empty((int(known.sum()), 2))
        if (~censored).any():
            data[~censored] = exact.mask_cons([g[known,j][~censored].copy()])[0]
        if censored.any():
            # Positive sentinel selects the author's censored branch. No violation size is supplied.
            data[censored] = partial.mask_cons([np.ones(censored.sum())])[0]
        dataset["CONSTRAINT"+str(j)] = (x[known], data)
    return dataset


def cbob(rows):
    import GPyOpt
    from models import GPMultipleConstraints
    from constraint_acquisition.eicb_cdf import AcquisitionEICB_CDF
    from utils import Sequential
    data = cbob_data(rows)
    model = GPMultipleConstraints(dataset=data, constraint_num=len(data)-1, classification=False)
    space = GPyOpt.Design_space(space=[dict(name="x%d"%i, type="continuous", domain=(0.,1.))
                                      for i in range(len(rows[0]["x"]))])
    opt = GPyOpt.optimization.AcquisitionOptimizer(space)
    acq = AcquisitionEICB_CDF(model, space, opt, classification=False, beta=2.)
    step = Sequential(acq, updating=False, is_sampling=False)
    return lambda: step.next_point(None, context_manager=None)[0]


def becbo(rows, seed):
    import torch
    from algorithms.becbo import BECBO
    from model import fit_classifier, fit_regressor
    x, y, g, sign, ok = arrays(rows)
    # Upstream maximizes Y and defines feasibility by C>=0. Unknown labels stay NaN.
    X, Y, C = map(torch.as_tensor, (x, -y, np.where(sign, -1., -g)))
    algo = BECBO(device=torch.device("cpu"), reg_type="gp", cls_type="de", eval_budget=64)
    algo.seed, algo.fun = seed, SimpleNamespace(name="X57")
    if torch.isfinite(C).all():
        algo.fit_surrogate(X, Y, C, save_cache=True)
    else:
        # Same calls in the same order as ConstrainedBO.fit_surrogate, filtering missing
        # labels separately. Never give an unobserved output a negative class.
        algo.cached_model = fit_regressor["gp"](X[ok], Y[ok], model=None)
        algo.cached_constraint_models = []
        for c in C.T:
            keep = torch.isfinite(c)
            labels = (c[keep]>=0).to(float)
            algo.cached_constraint_models.append(fit_classifier["de"](X[keep], labels))
    return lambda: algo.optimize(X, Y, C, load_cache=True).detach().cpu().numpy()


def native_step(arm, ask):
    """Observe BE-CBO's own random return without changing code, tensors or RNG."""
    if arm != "becbo":
        return ask(), False
    from algorithms.becbo import BECBO
    mon = sys.monitoring  # CPython 3.12; line numbers pinned by cbo_sources.json
    token = mon.COVERAGE_ID
    code = BECBO.optimize.__code__
    lines = set()
    mon.use_tool_id(token,"becbo-return-audit")
    try:
        mon.register_callback(token,mon.events.LINE,lambda _,line: lines.add(line))
        mon.set_local_events(token,code,mon.events.LINE)
        point = ask()
    finally:
        mon.set_local_events(token,code,0)
        mon.register_callback(token,mon.events.LINE,None)
        mon.free_tool_id(token)
    if (109 in lines)==(116 in lines):
        raise ValueError("Unrecognized BE-CBO return branch")
    return point, 109 in lines


def send(msg):
    print(json.dumps(msg, allow_nan=False), file=sys.__stdout__, flush=True)


def serve(init):
    arm, seed = init["arm"], init["seed"]
    for name, pin in PACKAGES[arm].items():
        if version(name) != pin:
            raise RuntimeError(f"Expected {name}=={pin}")
    packages = set(PACKAGES[arm]) | {"numpy","scipy"}
    if arm == "becbo":
        import torch
        from algorithms.becbo import BECBO
        torch.set_default_dtype(torch.double)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        packages.add("torch")
    else:
        from models import GPMultipleConstraints
        from constraint_acquisition.eicb_cdf import AcquisitionEICB_CDF
    np.random.seed(seed)
    send(dict(ref=SOURCES[arm]["ref"], versions={k:version(k) for k in sorted(packages)}))
    ask = None
    for line in sys.stdin:
        msg = json.loads(line)
        begin = monotonic()
        if "rows" in msg:
            rows = msg["rows"]
            ask = None  # release the previous slot before refitting
            ask = cbob(rows) if arm=="cbob" else becbo(rows,seed)
        elif msg != {"retry": True} or ask is None:
            raise ValueError("Expected native ask or retry")
        fitted = monotonic()
        fit = fitted-begin if "rows" in msg else 0.
        print("N",len(rows)+1,"FIT_SECONDS",fit,"RETRY","retry" in msg,flush=True)
        point, internal_random = native_step(arm,ask)
        point = np.asarray(point,dtype=float)
        if point.shape != (1,len(rows[0]["x"])) or not np.isfinite(point).all():
            raise ValueError("Invalid native output")
        search = monotonic()-fitted
        print("N",len(rows)+1,"SEARCH_SECONDS",search,flush=True)
        send(dict(u=point[0].tolist(),fit_seconds=fit,search_seconds=search,internal_random=internal_random))


if __name__ == "__main__":
    with redirect_stdout(sys.stderr), TemporaryDirectory() as folder:
        init = json.loads(sys.stdin.readline())
        stage(init["arm"], Path(init["source"]), Path(folder))
        serve(init)
