"""Offline equivalence to author calls on a fixed continuous toy problem. Never invokes RCAIDE."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import cbo_native as n


def compare(arm):
    seed=130363
    x=np.random.default_rng(seed).random((8,3))
    margin=x[:,0]-.6
    loss=x.sum(axis=1)
    rows=[dict(x=u.tolist(),g=[g],violation_only=[False],loss=y if g<=0 else None)
          for u,g,y in zip(x,margin,loss)]
    if arm=="cbob":
        from models import GPMultipleConstraints
        import GPyOpt
        from utils import Sequential
        from constraint_acquisition.eicb_cdf import AcquisitionEICB_CDF
        from benchmark.data_observation import SimEnvironmentMultiConstraints
        def direct():
            env=SimEnvironmentMultiConstraints(constraint_num=1,cons_partial=False,obj_partial=True)
            env.constraint=lambda x:[x[:,0]-.6]
            env.objective=lambda x:x.sum(axis=1)
            data=env.observer(x.copy(),f_print=False)
            for name,column in n.cbob_data(rows).items():
                for a,b in zip(column,data[name]):
                    np.testing.assert_array_equal(a,b)
            model=GPMultipleConstraints(data,constraint_num=1,classification=False)
            space=GPyOpt.Design_space(space=[dict(name="x%d"%j,type="continuous",domain=(0.,1.))
                                            for j in range(3)])
            acq=AcquisitionEICB_CDF(model,space,GPyOpt.optimization.AcquisitionOptimizer(space),
                                    classification=False,beta=2.)
            return Sequential(acq,updating=False,is_sampling=False).next_point(None)[0]
        np.random.seed(seed)
        original=direct()
        np.random.seed(seed)
        wrapped=n.cbob(rows)()
        partial=[dict(r,g=[None],violation_only=[True]) if r["loss"] is None else r for r in rows]
        ref=SimEnvironmentMultiConstraints(constraint_num=1,cons_partial=True)
        np.testing.assert_array_equal(n.cbob_data(partial)["CONSTRAINT0"][1],ref.mask_cons([margin.copy()])[0])
    elif arm=="becbo":
        import torch
        from algorithms.becbo import BECBO
        torch.set_default_dtype(torch.double)
        torch.set_num_threads(1)
        def reset():
            torch.manual_seed(seed)
            np.random.seed(seed)
        reset()
        algo=BECBO(torch.device("cpu"),reg_type="gp",cls_type="de",eval_budget=64)
        algo.seed,algo.fun=seed,SimpleNamespace(name="test")
        args=tuple(torch.tensor(t) for t in (x,-loss,-margin[:,None]))
        algo.fit_surrogate(*args,save_cache=True)
        original=algo.optimize(*args,load_cache=True).numpy()
        reset()
        wrapped,internal=n.native_step(arm,n.becbo(rows,seed))
        print("Internal random:",internal)
    else:
        raise ValueError(arm)
    np.testing.assert_array_equal(original,wrapped)
    print("PASS",arm,"identical first proposal",wrapped.tolist())


if __name__=="__main__":
    arm,source=sys.argv[1:]
    with TemporaryDirectory() as folder:
        n.stage(arm,Path(source),Path(folder))
        compare(arm)
