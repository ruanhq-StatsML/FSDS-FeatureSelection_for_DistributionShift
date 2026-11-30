"""FSDS source-compatible row scores for fixed-Judge evaluation.

Adapted from the supplied RF_domain_classifier, MMD_LOCO, and PO risk
construction. Feature attribution is not a sample score. No target gold is
accepted by the domain-score API. The PO score uses historical audits only.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _arrays(X_ref, X_new):
    a,b=np.asarray(X_ref,float),np.asarray(X_new,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not a.shape[1] or min(len(a),len(b))<3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('aligned finite 2D arrays; at least three rows per domain')
    return a,b


def _RF(X,T,seed,ntree):
    """User's RF depth and leaf rules, plus balanced domain priors."""
    return RandomForestClassifier(n_estimators=ntree,max_depth=max(2,int(np.round(np.sqrt(X.shape[1])))),
        min_samples_leaf=max(1,int(np.round(np.sqrt(len(X))//2))),class_weight='balanced',n_jobs=1,random_state=seed).fit(X,T)


def _rbf_gamma(a,b):
    # Same pooled median-distance rule as source, without O(n²p) broadcasting.
    ds=pdist(np.vstack([a,b]),metric='sqeuclidean'); pos=ds[ds>0]
    return 1/float(np.median(pos)) if len(pos) else 1.


def _witness_loco(a,b,z,topk=5):
    """Fixed-kernel MMD-LOCO and its local witness projection.

    Fit anchors a,b and held-out queries z are disjoint. Gamma is fixed for
    full and drop-one kernels; standardization is fixed by reference anchors.
    """
    center=a.mean(axis=0); scale=a.std(axis=0); scale=np.where(scale>1e-8,scale,1.)
    a,b,z=[(x-center)/scale for x in (a,b,z)]; gamma=_rbf_gamma(a,b)
    aa,bb,ab=[cdist(x,y,'sqeuclidean') for x,y in ((a,a),(b,b),(a,b))]
    za,zb=cdist(z,a,'sqeuclidean'),cdist(z,b,'sqeuclidean')
    K=lambda d:np.exp(-gamma*np.maximum(d,0))
    mmd=lambda d0,d1,d01:float(K(d0).mean()+K(d1).mean()-2*K(d01).mean())
    orig=mmd(aa,bb,ab); witness=K(zb).mean(axis=1)-K(za).mean(axis=1); v=np.empty(a.shape[1])
    for j in range(a.shape[1]):
        v[j]=orig-mmd(aa-(a[:,j,None]-a[None,:,j])**2,
            bb-(b[:,j,None]-b[None,:,j])**2,ab-(a[:,j,None]-b[None,:,j])**2)
    # Positive global VIMP weights, but signed local effects; no absolute/rank
    # transformation or monotonic sampling assumption.
    keep=np.argsort(-v,kind='stable')[:topk]; w=np.maximum(v[keep],0); local=np.zeros(len(z))
    if w.sum()>0:
        for j,weight in zip(keep,w/w.sum()):
            drop=K(zb-(z[:,j,None]-b[None,:,j])**2).mean(axis=1)-K(za-(z[:,j,None]-a[None,:,j])**2).mean(axis=1)
            local+=weight*(witness-drop)
    return witness,local,v,orig


def domain_scores(X_ref,X_new,seed=2026,ntree=150,max_n=120,topk=5):
    """Out-of-fold row scores and separate global attribution vectors.

    RF = balanced-prior domain probability (not a calibrated ratio).
    MMD = signed target-minus-reference witness.
    MMD_LOCO = positive-VIMP weighted signed drop-one witness difference.
    """
    a,b=_arrays(X_ref,X_new); X=np.vstack([a,b]); T=np.r_[np.zeros(len(a),int),np.ones(len(b),int)]
    scores=np.empty((len(X),3)); rf_vimp=[];mmd_vimp=[];mmd_stats=[]
    for fold,(tr,te) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(X,T)):
        model=_RF(X[tr],T[tr],seed+fold,ntree); scores[te,0]=model.predict_proba(X[te])[:,1];rf_vimp.append(model.feature_importances_)
        rng=np.random.default_rng(seed+fold);x0=tr[T[tr]==0];x1=tr[T[tr]==1]
        x0=rng.choice(x0,min(max_n,len(x0)),replace=False);x1=rng.choice(x1,min(max_n,len(x1)),replace=False)
        scores[te,1],scores[te,2],v,mmd=_witness_loco(X[x0],X[x1],X[te],topk)
        mmd_vimp.append(v);mmd_stats.append(mmd)
    return dict(rf=scores[len(a):,0],mmd=scores[len(a):,1],mmd_loco=scores[len(a):,2],
                rf_vimp=np.mean(rf_vimp,axis=0),mmd_vimp=np.mean(mmd_vimp,axis=0),
                domain_auc=roc_auc_score(T,scores[:,0]),mmd2_anchor=float(np.mean(mmd_stats)))


def RF_domain_classifier(X_ref,X_new,seed=0,return_scores=False):
    """Legacy-style VIMP return by default; optionally return the row score too."""
    s=domain_scores(X_ref,X_new,seed=seed)
    return (s['rf_vimp'],s['rf']) if return_scores else s['rf_vimp']


def MMD_LOCO(X_ref,X_new,seed=0,return_scores=False,max_n=120):
    """Legacy-style VIMP return; no claim of raw unstandardized numerical equality."""
    s=domain_scores(X_ref,X_new,seed=seed,max_n=max_n)
    return (s['mmd_vimp'],s['mmd_loco']) if return_scores else s['mmd_vimp']


def pseudo_outcome(Y,T,mu0,mu1,pi,clip=.01):
    """Same doubly robust pseudo-outcome as the supplied po_risk."""
    Y,T,mu0,mu1,pi=[np.asarray(x).ravel() for x in (Y,T,mu0,mu1,pi)]
    e=np.clip(pi,clip,1-clip)
    return mu1-mu0+(Y-np.where(T==1,mu1,mu0))*(T-e)/(e*(1-e))


def po_risk(tau,Y,T,mu0,mu1,pi,clip=1e-3):
    return float(np.mean((pseudo_outcome(Y,T,mu0,mu1,pi,clip)-np.asarray(tau).ravel())**2))


def _rf_reg(X,y,seed,ntree):
    # RF regressor conventions from the provided ModelRegistry/config.
    return RandomForestRegressor(n_estimators=ntree,max_features=max(1,round(X.shape[1]/3)),
        min_samples_leaf=max(1,round(np.sqrt(len(X))/2)),n_jobs=1,random_state=seed).fit(X,y)


def historical_po_score(X_ref,L_ref,X_past,L_past,X_new,seed=2026,ntree=150,clip=.01,
                        model_registry=None,model_m='rf_regressor',model_e='logistic_classifier',model_tau='rf_regressor'):
    """Predict signed historical change in E[residual² | X] on current rows.

    T=0 labeled reference, T=1 previous audited wave. No current Y or loss.
    Cross-fit nuisances, then fit RF on the pooled DR pseudo-outcomes. This
    is the row-level tau learner underlying PO-risk, not PermuCATE VIMP.
    """
    X_new=np.asarray(X_new,float)
    if X_past is None:
        return dict(po=np.zeros(len(X_new)),po_available=0.,po_overlap=np.nan)
    a,b=_arrays(X_ref,X_past);L=np.r_[np.asarray(L_ref,float).ravel(),np.asarray(L_past,float).ravel()]
    X=np.vstack([a,b]);T=np.r_[np.zeros(len(a),int),np.ones(len(b),int)];psi=np.empty(len(X));prop=np.empty(len(X))
    if len(L)!=len(X) or not np.isfinite(L).all() or np.any((L<0)|(L>1)):
        raise ValueError('historical squared residuals must be in [0,1]')
    def reg(x,y,z,s,key):
        if model_registry is None:return _rf_reg(x,y,s,ntree).predict(z)
        spec=model_registry[key];return np.asarray(spec['predict'](spec['fit'](x,y,seed=s),z)).ravel()
    def propensity(x,t,z,s):
        if model_registry is None:return make_pipeline(StandardScaler(),LogisticRegression(max_iter=200,random_state=s)).fit(x,t).predict_proba(z)[:,1]
        spec=model_registry[model_e];return np.asarray(spec['predict'](spec['fit'](x,t,seed=s),z)).ravel()
    for fold,(tr,te) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(X,T)):
        a0,a1=tr[T[tr]==0],tr[T[tr]==1]
        mu0=reg(X[a0],L[a0],X[te],seed+fold,model_m);mu1=reg(X[a1],L[a1],X[te],seed+fold+10,model_m)
        # Logistic propensity from registry convention, standardized for stability.
        e=propensity(X[tr],T[tr],X[te],seed+fold)
        prop[te]=e;psi[te]=pseudo_outcome(L[te],T[te],mu0,mu1,e,clip)
    tau=reg(X,psi,X_new,seed+100,model_tau)
    return dict(po=np.clip(tau,-1,1),po_available=1.,po_overlap=float(np.mean((prop>=.05)&(prop<=.95))))


def fsds_score_wrapper(X_ref,X_new,*,po_reference=None,po_previous=None,seed=2026,ntree=150,max_n=120,model_registry=None):
    """One public entry point: row scores + global RF/MMD feature attributions.

    Optional PO inputs are (historical X, historical squared judge residual).
    Neither of the PO inputs may contain the current pool's unrevealed labels.
    """
    out=domain_scores(X_ref,X_new,seed=seed,ntree=ntree,max_n=max_n)
    if po_previous is None:
        out.update(po=np.zeros(len(X_new)),po_available=0.,po_overlap=np.nan)
    else:
        if po_reference is None:raise ValueError('PO reference requires historical gold')
        out.update(historical_po_score(*po_reference,*po_previous,X_new,seed=seed,ntree=ntree,model_registry=model_registry))
    return out
