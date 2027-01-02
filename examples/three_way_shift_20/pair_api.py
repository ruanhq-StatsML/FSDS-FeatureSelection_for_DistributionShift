"""Small i.i.d. DR learner for a pre-specified response and two groups.

The caller supplies an independent development / validation split. Arbitrary W,
including continuous covariates, can be passed. This is a predictive diagnostic.
It does not silently attach a permutation p-value to a continuous-conditioning problem.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor

def dr_response(y,d,z,dev,*,omit=(),propensity=None,outcome=None,final=None,
                splits=3,seed=2451,clip=.03):
    """Fit AIPW on development folds, freeze models and check paired PO loss.

    y, d, z, dev have shapes (n,), (n,), (n,q), (n,). d is binary, dev boolean.
    omit lists columns of z dropped ONLY from the second-stage regression.
    Use a sklearn binary probabilistic classifier for propensity, a regressor for
    each conditional mean and a regressor for the second stage.
    """
    y=np.asarray(y,float);d=np.asarray(d);z=np.asarray(z,float);dev=np.asarray(dev)
    if (y.ndim!=1 or d.shape!=y.shape or z.ndim!=2 or len(z)!=len(y) or
        dev.shape!=y.shape or dev.dtype.kind!='b' or not (~dev).any() or not dev.any()):
        raise ValueError('Use one-dimensional y, d and boolean dev with 2D z and both splits.')
    if not np.isfinite(y).all() or not np.isfinite(z).all() or not np.isin(d,[0,1]).all():
        raise ValueError('Require finite data and binary d.')
    d=d.astype(int);q=z.shape[1]
    if not 0<clip<.5 or np.bincount(d[dev],minlength=2).min()<splits:
        raise ValueError('Check clipping level and support of both arms in development.')
    if not set(omit).issubset(range(q)): raise IndexError('omit must index z.')
    common=dict(n_estimators=150,min_samples_leaf=12,random_state=seed,n_jobs=1)
    if propensity is None:propensity=RandomForestClassifier(**common)
    if outcome is None:outcome=RandomForestRegressor(**common)
    if final is None:final=RandomForestRegressor(**common)
    def predict(est,x,target,x_new,prob=False):
        if not x.shape[1]:return np.full(len(x_new),np.mean(target))
        model=clone(est).fit(x,target)
        if prob:return model.predict_proba(x_new)[:,1]
        return model.predict(x_new)
    po=np.zeros(len(y)); raw_e=np.zeros(len(y))
    def score(a,b):
        raw_e[b]=predict(propensity,z[a],d[a],z[b],True)
        e=np.clip(raw_e[b],clip,1-clip)
        m0,m1=[predict(outcome,z[a[d[a]==t]],y[a[d[a]==t]],z[b]) for t in (0,1)]
        po[b]=m1-m0+d[b]*(y[b]-m1)/e-(1-d[b])*(y[b]-m0)/(1-e)
    A=np.flatnonzero(dev);B=np.flatnonzero(~dev)
    folds=StratifiedKFold(n_splits=splits,shuffle=True,random_state=seed)
    for a,b in folds.split(z[A],d[A]):score(A[a],A[b])
    score(A,B)
    def fit(cols):return predict(final,z[A][:,cols],po[A],z[B][:,cols])
    full=fit(list(range(q))); reduced=fit([k for k in range(q) if k not in omit])
    gains=(po[B]-reduced)**2-(po[B]-full)**2
    return dict(indices=B,phi=po[B],direction=full,reduced=reduced,paired_gain=gains,
          mean_gain=float(gains.mean()),gain_vs_zero=float((2*full*po[B]-full**2).mean()),
          projected_score=float((full*po[B]).mean()),
          raw_propensity=raw_e[B],fraction_clipped=float(np.mean((raw_e[B]<clip)|(raw_e[B]>1-clip))))
def threshold(X,j,k,a,b,dev,**kwargs):
    """Single population. W contains all columns except j,k, in their original order."""
    X=np.asarray(X)
    if not (0<=j<X.shape[1] and 0<=k<X.shape[1] and j!=k):raise ValueError('Choose two distinct columns.')
    return dr_response(X[:,j]<=a,X[:,k]<=b,np.delete(X,[j,k],axis=1),dev,**kwargs)
def batch(X,t,j,k,dev,h=lambda u:u,**kwargs):
    """Compare h(Xj) across batches, then remove Xk only from the second stage."""
    X=np.asarray(X);cols=[v for v in range(X.shape[1]) if v!=j]
    if not 0<=j<X.shape[1] or k not in cols:raise ValueError('Choose two distinct columns.')
    return dr_response(h(X[:,j]),t,X[:,cols],dev,omit=[cols.index(k)],**kwargs)
