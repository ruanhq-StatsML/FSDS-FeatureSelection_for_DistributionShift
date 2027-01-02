from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import sparse
BASE=Path(__file__).resolve().parent
@lru_cache(None)
def pick():
    x=np.load(BASE/'data/pick.npy')
    return ((x-x.mean(0,dtype='d'))/x.std(0,dtype='d')).astype('f')
@lru_cache(None)
def rag():
    x=sparse.load_npz(BASE/'data/ragtruth.npz')
    return x,x.tocsc(),x.getnnz(axis=0)/x.shape[0]
def make(source,kind,a,n,p,k,rep):
    """Assignment precedes intervention. Same base rows/support across strengths."""
    rng,rs,ri=[np.random.default_rng(s) for s in np.random.SeedSequence([2451,rep]).spawn(3)]
    proxies=np.array([],int);act=None
    if source in ('Gaussian','Block'):
        X=rng.standard_normal((2*n,p),dtype=np.float32)
        if source=='Block':
            f=rng.standard_normal((2*n,p//10),dtype=np.float32)
            X*=np.float32(np.sqrt(.2)); X.reshape(2*n,p//10,10)[:]+=np.float32(np.sqrt(.8))*f[:,:,None]
            blocks=rs.choice(p//10,k,replace=False)
            S=blocks*10+rs.integers(0,10,k)
            proxies=np.setdiff1d((blocks[:,None]*10+np.arange(10)).flatten(),S)
        else:
            S=rs.permutation(p)[:k]
    elif source=='Pick':
        z=pick();ix=rng.permutation(len(z))[:2*n]
        X=z[ix].copy()
        S=rs.permutation(p)[:k]
    elif source in ('RAG','Rare'):
        z,c,df=rag();ix=rng.permutation(z.shape[0])[:2*n]
        X=z[ix].toarray(order='C')
        lo,hi=(.1,.5) if source=='RAG' else (.005,.02)
        S=rs.permutation(np.flatnonzero((df>=lo)&(df<hi)))[:k]
    else: raise ValueError(source)
    assert X.shape==(2*n,p) and len(S)==k
    Y=X[n:];before=Y[:,S].copy()
    sign=ri.choice([-1.,1.],size=k).astype('f')
    if kind=='mean':
        Y[:,S]+=a*sign
    elif kind=='spread':
        Y[:,S]*=a
    elif kind=='local':
        mask=ri.random(n)<a
        Y[np.ix_(mask,S)] +=2.*sign
    elif kind=='corr':
        # k/2 disjoint pairs with N(0,1) marginals. Score both endpoints.
        i,j=S[::2],S[1::2]
        X[:n,j]=a*X[:n,i]+np.sqrt(1-a*a)*X[:n,j]
        Y[:,j]=-a*Y[:,i]+np.sqrt(1-a*a)*Y[:,j]
    elif kind=='propagate':
        # One source per block. All neighbors move by 0.8 of the change.
        for j,v in zip(S,sign):
            Y[:,10*(j//10):10*(j//10)+10]+=.8*v*a
            Y[:,j]+=.2*v*a
    elif kind=='shuffle':
        for j in S:Y[:,j]=Y[ri.permutation(n),j]
    elif kind=='drop':
        Y[:,S]*=(ri.random((n,k))>=a)
    elif kind=='insert':
        # Set a random fraction of zeros to observed positive weights from the fixed corpus.
        u=ri.random((n,k))
        for d,j in enumerate(S):
            m=(Y[:,j]==0)&(u[:,d]<a)
            Y[m,j]=ri.choice(c.data[c.indptr[j]:c.indptr[j+1]],n)[m]
    elif kind!='null': raise ValueError(kind)
    act=(before!=Y[:,S]).sum(0)
    return X,S,proxies,act

def grid():
    # source, mechanism, strength, n per domain, p, k, use MMD
    rows=[]
    def add(s,n,p,k,mechanisms,mmd=True):
        for t,aa in mechanisms.items():
            for a in aa: rows.append((s,t,a,n,p,k,int(mmd)))
    for n in [100,250]:
        add('Gaussian',n,10000,10,dict(null=[0],mean=[.15,.3,.6],spread=[1.25,1.75],local=[.1,.25],corr=[.85]),n==100)
        add('Block',n,10000,10,dict(mean=[.3,.6],propagate=[.6]),n==100)
        add('Pick',n,2304,10,dict(null=[0],mean=[.15,.3,.6],spread=[1.25,1.75],shuffle=[1]),True)
        add('RAG',n,10000,10,dict(null=[0],drop=[.5,.9],insert=[.05,.15,.3],spread=[1.75],shuffle=[1]),n==100)
        add('Rare',n,10000,10,dict(null=[0],drop=[.9]),n==100)
    for p in [1000,50000]:
        add('Gaussian',100,p,10,dict(mean=[.3,.6]),p==1000)
    for k in [1,50]:
        add('Gaussian',100,10000,k,dict(mean=[.6]))
    add('Gaussian',50,100000,10,dict(mean=[.6,1.0]),False)
    add('Gaussian',500,10000,10,dict(mean=[.15,.3,.6],spread=[1.75]),False)
    add('RAG',500,10000,10,dict(drop=[.9],insert=[.15]),False)
    return rows
