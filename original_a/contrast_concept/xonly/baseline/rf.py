"""FSDS binary domain forest. Strict per-row OOB, common permutations."""
import numpy as np
from rf_source import ModelVIMPRegistry,_brier_risk
import ctypes as ct
from pathlib import Path
import os,subprocess
src=Path(__file__).resolve().with_name('path.cpp')
lib=src.with_suffix('.so')
if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
    tmp=lib.with_suffix('.tmp'+str(os.getpid()))
    subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
    os.replace(tmp,lib)
dll=ct.CDLL(str(lib))
dll.vimp.restype=dll.ks.restype=None
dll.vimp.argtypes=[ct.c_int]*4+[ct.c_void_p]*12
dll.ks.argtypes=[ct.c_int]*2+[ct.c_void_p]*2
def marginal(X):
    N,p=X.shape;n=N//2
    assert N==2*n and X.flags.c_contiguous and X.dtype==np.float32
    ks=np.zeros(p);dll.ks(n,p,X.ctypes.data,ks.ctypes.data)
    a,b=X[:n],X[n:]
    mu=abs(b.mean(0,dtype=float)-a.mean(0,dtype=float))
    se=np.sqrt((a.var(0,ddof=1,dtype=float)+b.var(0,ddof=1,dtype=float))/n)
    return {'Welch':mu/np.maximum(se,1e-15),'KS':ks}
def calc(X, y, rf, perm):
    N,p=X.shape;B=perm.shape[1]
    trees=[tr.tree_ for tr in rf.estimators_]
    off=np.cumsum([0]+[t.node_count for t in trees],dtype=np.int32)
    def col(name,typ):
        return np.concatenate([getattr(t,name) for t in trees]).astype(typ)
    oob=np.stack([np.bincount(ix,minlength=N)==0 for ix in rf.estimators_samples_])
    vals=col('value',float)[:,0,:]
    prob=np.ascontiguousarray(vals[:,1]/vals.sum(1))
    score,pred=np.zeros(p),np.zeros(N)
    arr=[X,perm,off,col('children_left','i'),col('children_right','i'),col('feature','i'),
         col('threshold',float),prob,oob,y,score,pred]
    assert X.dtype==np.float32 and perm.dtype==np.int32 and y.dtype==float
    assert all(v.flags.c_contiguous for v in arr)
    dll.vimp(N,p,len(trees),B,*[v.ctypes.data for v in arr])
    assert np.isfinite(pred).all()
    return score,pred
def run_rf(X,seed,T=150,B=10):
    N,p=X.shape
    y=np.repeat([0.,1.],N//2)
    rf=ModelVIMPRegistry(ntree=T,nthread=1).make_rf_classifier().fit(X,y,seed)
    rng=np.random.default_rng(seed+903)
    perm=np.column_stack([rng.permutation(N) for b in range(B)]).astype('i')
    scores,pred=calc(X,y,rf,perm)
    fi=rf.feature_importances_
    return {'RF-OOB':scores,'RF-MDI':fi},pred
