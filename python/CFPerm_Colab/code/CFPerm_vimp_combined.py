"""PermuCATE path of cfperm_feature_pvals_with_alter for the continuous A/B designs."""
import numpy as np
from model_registry_class import ModelRegistry
from uploaded_rules import uploaded_rules
from scipy.stats import rankdata
from CFPerm_AB import q_parts, replacements, vimp as vimp_direct

MODEL_REGISTRY = ModelRegistry(ntree=150, nthread=1).as_r_style_dict()


def decisions(imp, perm_imp, top_k=1, level_feature=.95, level_across_feature=.99, nominal_level=.05):
    """imp is p-dimensional. perm_imp has one permutation per column."""
    imp, perm_imp = np.asarray(imp), np.asarray(perm_imp)
    V = np.column_stack([imp, perm_imp])
    if not np.isfinite(V).all() or V.shape[1]<2:
        raise ValueError("Incomplete VIMP")
    out = uploaded_rules(imp,perm_imp,top_k,level_feature,level_across_feature,nominal_level)
    P = np.vstack([rankdata(-x,method="max") for x in (abs(V).sum(0),abs(V).max(0))])/V.shape[1]
    q = P.min(axis=0)
    p = np.mean(q<=q[0])
    out.update(p_summax=p, rej_summax=int(p<=nominal_level),
               q1_upper=np.quantile(perm_imp,level_feature,axis=1))
    return out


def permuCATE_vimp(X,Y,W,train,test,e,bank,star,seed,fit_m,fit_tau,score):
    a,b = train[W[train]==0], train[W[train]==1]
    mu0 = fit_m(X[a],Y[a],seed=seed).predict(X)
    mu1 = fit_m(X[b],Y[b],seed=seed).predict(X)
    psi = mu1-mu0 + (Y-np.where(W==1,mu1,mu0))*(W-e)/(e*(1-e))
    tau = fit_tau(X[train],psi[train],seed=seed+3)
    V = score(tau,X[test],psi[test],bank)
    return V,tau.predict(star),psi[test]


def cfperm_feature_pvals_with_alter(
    X,Y,W,vec=None,vimp='permucate',seed=0,n_perm=999,n_perm_cate=50,n_splits=5,
    top_k=1,level_feature=.95,level_across_feature=.99,clip_e=.01,
    clip_wtilde=1e-3,nominal_level=.05,model_m='rf_regressor',model_e='rf_classifier',
    model_tau='rf_regressor',model_nu='rf_regressor',model_nu_binaryclassifier='logistic_classifier',
    model_nu_multiclassifier='multinomial_classifier',n_estimators=120,*,streams=None,native=False,monitor=None
):
    """Continuous RF design. Permute only W and refit every label-dependent component."""
    if vimp!='permucate' or n_perm_cate!=50:
        raise ValueError("This experiment uses PermuCATE with 50 feature shuffles.")
    X=np.ascontiguousarray(X,float)
    W=np.asarray(W,int).ravel()
    Y=np.asarray(Y,float)
    Y=Y.reshape(len(X))
    if streams is None:
        streams=dict(labels=seed,fit=seed,inner=seed,star=seed+1,split=seed+2)
    rng=np.random.default_rng(streams["labels"])
    n,p=X.shape
    train,test=np.array_split(np.random.default_rng(streams["split"]).permutation(n),2)
    star=np.random.default_rng(streams["star"]).normal(size=(1000,p))
    seed=streams["fit"]
    fit_m,fit_tau,fit_nu=[MODEL_REGISTRY[k]["fit"] for k in [model_m,model_tau,model_nu]]
    score=vimp_direct
    if native:
        if X.shape!=(1000,20) or {model_m,model_tau,model_nu}!={"rf_regressor"}:
            raise ValueError("Use native=False outside the 20-dimensional RF design.")
        from native.cart import rf
        from native.sweep import sweep
        fit_m=fit_tau=fit_nu=rf
        score=sweep
    ps=MODEL_REGISTRY[model_e]
    bank=replacements(X,train,test,streams,fit_nu)
    scores=np.empty((n_perm+1,p+4))
    for b in range(n_perm+1):
        if monitor is not None:
            monitor["b"]=b
        W_b=W if b==0 else rng.permutation(W)
        assert W_b.sum()==W.sum()
        learner=ps["fit"](X[train],W_b[train],seed=seed+2)
        raw=ps["predict"](learner,X)
        e=np.clip(raw,clip_e,1-clip_e)
        V,tau,psi=permuCATE_vimp(X,Y,W_b,train,test,e,bank,star,seed,fit_m,fit_tau,score)
        scores[b,:p]=V
        scores[b,p:]=*q_parts(tau),W_b[train].sum()
        if not all(np.isfinite(z).all() for z in (scores[b],tau,psi,raw)):
            raise ValueError(f"Nonfinite fit at labeling {b}")
        if b==0:
            obs=dict(tau0=tau,propensity=raw[test],pseudo=psi,train=train,test=test)
    result=decisions(scores[0,:p],scores[1:,:p].T,top_k,level_feature,level_across_feature,nominal_level)
    p_Q=np.mean(scores[:,p]>=scores[0,p])
    result.update(scores=scores,p_Q=p_Q,rej_Q=int(p_Q<=nominal_level),**obs)
    return result
