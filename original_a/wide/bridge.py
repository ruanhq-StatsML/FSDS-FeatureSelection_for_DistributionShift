"""Sparse and dense supports on common Gaussian draws. Reference before target."""
import numpy as np
cases=[kind+'_'+str(k) for kind in ['mean','scale','nonlinear','corr'] for k in (2,8)]
def bridge(case,rep):
    kind,k=case.split('_');k=int(k)
    return dense(kind,k,20,100,rep)
def dense(kind,k,p,n,rep):
    seed=2451+7919*rep
    g,r=np.random.default_rng(seed),np.random.default_rng(seed+133)
    X=g.standard_normal((2*n,p),dtype='f')
    S=r.permutation(p)[:k]; signs=r.choice([-1.,1.],size=k)
    Y=X[n:];z=Y[:,S].copy()
    if kind=='mean':Y[:,S]+=signs*.6
    elif kind=='energy':Y[:,S]+=signs*.6*np.sqrt(10/k)
    elif kind=='scale':Y[:,S]*=1.75
    elif kind=='nonlinear':Y[:,S]+=.5*(.75*np.sin(z)+.35*z*z+.25*z*np.roll(z,-1,axis=1))
    elif kind=='corr':
        a,b=S[::2],S[1::2]
        X[:n,b]=.85*X[:n,a]+np.sqrt(1-.85**2)*X[:n,b]
        Y[:,b]=-.85*Y[:,a]+np.sqrt(1-.85**2)*Y[:,b]
    elif kind!='null':raise ValueError(kind)
    return np.ascontiguousarray(X),S,seed
