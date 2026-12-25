from pathlib import Path
import sys,ctypes as ct,json
import numpy as np
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'frozen'))
import model
CFG=json.loads((ROOT/'protocol.json').read_text())
lib=ct.CDLL(str(ROOT/'screen.so'))
ptr=np.ctypeslib.ndpointer
lib.screen.argtypes=[ptr(np.float64,2,flags='C_CONTIGUOUS'),ct.c_int,ptr(np.int32,1,flags='C_CONTIGUOUS'),ptr(np.int32,1,flags='C_CONTIGUOUS')]
lib.screen.restype=None
def tags(a):
    return (a[:,12:]*[5,3,2,5]).astype(np.int32)
def screen(a):
    a=np.ascontiguousarray(a)
    f=tags(a)[:,-1].copy()
    ok=np.zeros(len(a),np.int32)
    lib.screen(a[:,:15].copy(),len(a),f,ok)
    return ok.astype(bool)
def call(x):
    f=model.FAMILIES[int(x[-1]*5)]
    r=model.evaluate(x[:15],f)
    if r['status'] not in ('energy_stop','complete_over','feasible'):raise ValueError(('inconsistent filter',x,r))
    return dict(x=x.tolist(),family=f,**r)
def init(seed):
    a=qmc.Sobol(16,scramble=True,seed=seed).random_base2(9)
    ok=screen(a)
    ix=np.flatnonzero(ok)[:64]
    assert len(ix)==64
    return a[ix],ix+1
