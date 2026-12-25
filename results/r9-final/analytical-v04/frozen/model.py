"""Inputs and stage conventions inherited from v0.1. C++17 + NumPy."""
from pathlib import Path
import os, ctypes as c, subprocess
import numpy as np
from baseline import RANGES,FAMILIES,STAGES,NVAR,LIMIT,DISTANCE
ROOT=Path(__file__).resolve().parent
lib=ROOT/'engine.so'
cpp=ROOT/'engine.cpp'
if not lib.exists() or lib.stat().st_mtime<cpp.stat().st_mtime:
    cmd=[os.environ.get('CXX','g++'),'-std=c++17','-O3','-fPIC','-shared',str(cpp),'-o',str(lib)]
    if subprocess.call(cmd+['-fopenmp']):subprocess.check_call(cmd)
sim=c.CDLL(str(lib)).simulate
ptr=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
sim.argtypes=[ptr,c.c_int,c.c_int,ptr,c.c_int,c.c_int,c.c_double,c.c_double]
sim.restype=None
CODES={-12:'rotation',-10:'liftoff_solve',-11:'obstacle',-1:'clearance',-2:'mass',-3:'stall',-4:'runway',-5:'climb_or_speed',-6:'power',
       -7:'dynamic_stall',-8:'pack_limit',1:'energy_stop',2:'complete_over',3:'feasible'}
def batch(u,family,mode=0,flags=0,step=None,res=.025):
    u=np.ascontiguousarray(u,dtype=float)
    if u.ndim!=2 or u.shape[1]!=NVAR or not np.isfinite(u).all() or np.any((u<0)|(u>=1)):
        raise ValueError('Expected n by 15 in [0,1)')
    if mode not in (0,1,2,3) or not (0<=flags<=127 and not(flags&32 and flags&64)) or (step is not None and not 10<=step<=500) or not .01<=res<=.04:
        raise ValueError('Invalid audit settings')
    out=np.full((len(u),80),np.nan)
    if step is None:
        step=125.
        flags|=128
    sim(u,len(u),FAMILIES.index(family),out,mode,flags,step,res)
    return out
def trajectory(a):
    return a[:,20:].reshape(-1,10,6)
def evaluate(x,family):
    a=batch([x],family)
    s=trajectory(a)[0,:int(a[0,1])]
    code=int(a[0,0])
    # Public record contains only quantities actually observed.
    energy=float(s[-1,2]) if len(s) else None
    return dict(status=CODES[code],n_stages=len(s),complete=bool(code>=2),
        observed_kwh=energy,final_kwh=energy if code>=2 else None,
        margin_upper_kwh=LIMIT-energy if code==1 else None,
        feasible=code==3,minutes=float(a[0,3]) if code>=2 else None,
        energy_increments_kwh=np.diff(np.r_[0,s[:,2]]).tolist(),hours_elapsed=(s[:,1]/3600).tolist())
