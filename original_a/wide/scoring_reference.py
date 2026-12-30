import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys,ctypes as ct,subprocess
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'baseline'))
import numpy as np
from scipy.spatial.distance import pdist,squareform
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import ExtraTreesClassifier
from rf import calc, marginal,ModelVIMPRegistry
from mmd import fast_mmd
import copy
from functools import lru_cache
def hs(X):
    lib=BASE/'hs.so'
    if not lib.exists():
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-fPIC','-shared','-O3','-march=native','-ffast-math',str(BASE/'hs.cpp'),'-o',str(lib)],check=True)
    fn=ct.CDLL(str(lib)).hscore
    fn.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_void_p,ct.c_void_p];fn.restype=None
    d=squareform(pdist(X,'sqeuclidean'))[np.tril_indices(len(X),-1)];xx=np.ascontiguousarray(X.T,dtype='d')
    med=np.median(np.sqrt(d[d>0])) if d.max()>0 else 1.
    a=np.zeros(X.shape[1]);b=np.zeros_like(a)
    fn(*X.shape,xx.ctypes.data,d.ctypes.data,1/(2*med**2+1e-12),a.ctypes.data,b.ctypes.data)
    return {'HSIC1':a.round(14),'HSICmed':b.round(14)}
def cmax(X):
    n,p=len(X)//2,X.shape[1]
    def z(a):
        a=a-a.mean(0);return np.ascontiguousarray((a/np.maximum(np.linalg.norm(a,axis=0),1e-9)).T)
    a=z(X[:n]);b=z(X[n:]);out=np.zeros(p)
    for j in range(0,p,384):
        d=abs(a[j:j+384]@a.T-b[j:j+384]@b.T)
        np.fill_diagonal(d[:,j:],0)
        out[j:j+384]=d.max(1)
    return out
def bf(X):
    n=len(X)//2
    def side(Z):
        z=np.abs(Z-np.median(Z,axis=0)).astype('d')
        return z.mean(0),z.var(0,ddof=1)
    m,v=side(X[:n]); m1,v1=side(X[n:])
    return abs(m-m1)/np.maximum(np.sqrt((v+v1)/n),1e-15)
def extra(X,seed,do_corr=True,do_hs=True,do_et=True):
    n,p=len(X)//2,X.shape[1];y=np.repeat([-1.,1.],n)
    a,b=X[:n],X[n:]
    sc={}
    sc['BF']=bf(X)
    sd=np.maximum(X.std(0,dtype='d'),1e-9)
    sc['W1']=(np.abs(np.sort(a,axis=0)-np.sort(b,axis=0)).mean(0,dtype='d')/sd).round(10)
    sc['VarGap']=abs(a.var(0,dtype='d')-b.var(0,dtype='d'))/sd**2
    if do_corr:sc['CorrMax']=cmax(X)
    if do_hs:sc.update(hs(X))
    Z=np.ascontiguousarray(((X-X.mean(0,dtype='d'))/sd).astype('f'))
    sc['Ridge']=abs(Ridge(alpha=2*n,fit_intercept=False,solver='cholesky').fit(Z,y).coef_)
    sc['L1logit']=abs(LogisticRegression(solver='liblinear',C=.3,l1_ratio=1.,random_state=seed,max_iter=600).fit(Z,y).coef_[0])
    if do_et:
        sc['ExtraTrees']=ExtraTreesClassifier(n_estimators=100,min_samples_leaf=max(1,round(np.sqrt(2*n)/2)),n_jobs=1,random_state=seed).fit(X,y).feature_importances_
    return sc
def forest(X,S,seed,trees=(150,)):
    y=np.repeat([0.,1.],len(X)//2);n=len(y)//2
    fit=ModelVIMPRegistry(ntree=max(trees),nthread=1).make_rf_classifier().fit(X,y,seed)
    rng=np.random.default_rng(seed+903)
    perm=np.column_stack([rng.permutation(len(X)) for b in range(10)]).astype('i')
    out=[]
    for t in trees:
        rf=copy.copy(fit);rf.estimators_=fit.estimators_[:t];rf.n_estimators=t
        o,pred=calc(X,y,rf,perm)
        mdi=rf.feature_importances_
        if len(trees)>1:
            counts=np.bincount(np.concatenate([z.tree_.feature[z.tree_.feature>=0] for z in rf.estimators_]),minlength=X.shape[1])
            split=(counts[S]>0).mean();all_split=(counts>0).mean();avg=counts[S].mean()
        else: split=(mdi[S]>0).mean();all_split=(mdi>0).mean();avg=None
        out.append((t,dict(split=split,all_split=all_split,mean_splits=avg,domain_auc=(rankdata(pred)[n:].sum()-n*(n+1)/2)/n**2),{'RF-OOB':o,'RF-MDI':mdi}))
    return out
def measure(score,S,tie):
    # Exact expected hits for uniform random tie-breaking at the threshold.
    p=len(score); k=len(S)
    assert np.isfinite(score).all() and len(np.unique(S))==k
    if k==p:return dict(auc=None,f1=None,hits=None,adjusted=None,precision10=None,frac=None,zeros=float(np.mean(score==0)))
    r=rankdata(score);auc=(r[S].sum()-k*(k+1)/2)/(k*(p-k))
    o=np.lexsort((tie,-score));y=np.zeros(p,bool);y[S]=True
    hits=int(y[o[:k]].sum());f=hits/k
    edge=score[o[k-1]];sel=score==edge
    frac=(np.sum(score[S]>edge)+(k-np.sum(score>edge))*y[sel].mean())/k
    return dict(auc=float(auc),f1=f,hits=hits,adjusted=(f-k/p)/(1-k/p),precision10=y[o[:min(10,p)]].mean(),frac=float(frac),zeros=float(np.mean(score==0)))
def all_scores(X,S,seed,trees=(150,),corr=True,hsic=True,et=True):
    X=np.ascontiguousarray(X,dtype='f')
    n=len(X)//2;p=X.shape[1]
    assert X.shape==(2*n,p) and np.isfinite(X).all()
    tie=np.random.default_rng(seed+107).random(p)
    rows=[]
    for t,info,sc in forest(X,S,seed,trees):
        for m,v in sc.items():rows.append(dict(method=m,trees=t,**info,**measure(v,S,tie)))
    extra_scores=extra(X,seed,corr,hsic,et)
    extra_scores.update(marginal(X))
    extra_scores['MMD']=fast_mmd(X[:n],X[n:]).round(14)
    for m,v in extra_scores.items():
        rows.append(dict(method=m,trees=0,**measure(v,S,tie)))
    return rows
