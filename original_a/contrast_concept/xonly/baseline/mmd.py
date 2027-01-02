"""Exact LOCO-MMD for finite dense inputs, one C++ thread. No subsampling.
The parent code calls fast_mmd(X0,X1) with all rows in each design.
"""
import os
import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np

def _load():
    src=Path(__file__).resolve().with_suffix('.cpp')
    lib=src.with_name('mmd_core.so')
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        tmp=lib.with_suffix('.tmp'+str(os.getpid()))
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-march=native',
                        '-ffast-math','-fPIC','-shared',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,lib)
    func=ct.CDLL(str(lib)).scores
    fp=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    func.argtypes=[fp,ct.c_int,ct.c_int,ct.c_int,fp]
    func.restype=None
    return func

_scores=_load()

def fast_mmd(X0, X1):
    z=np.ascontiguousarray(np.vstack((X0,X1)).T,dtype=np.float64)
    if not np.isfinite(z).all(): raise ValueError('Expected finite values')
    p,N=z.shape
    n,m=len(X0),len(X1)
    if N>20000 or p*N>2**31-1: raise ValueError('Batch exceeds integer range')
    out=np.zeros(p,dtype=np.float64)
    if min(n,m)>=2 and p:
        _scores(z,n,m,p,out)
    return out
