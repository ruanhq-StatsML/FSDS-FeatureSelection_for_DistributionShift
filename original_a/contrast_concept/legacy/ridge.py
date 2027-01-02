"""FSDS with regularized continuous regressions. Run from this directory."""
from itertools import product
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.linear_model import Ridge, RidgeCV, Lasso, ElasticNet
from sklearn.model_selection import StratifiedKFold

from FSDS_L2_Path import (generate, SEEDS, NOISE, SETTINGS, moments, outcome, shuffles,
                          default_model_registry, node_matrix, gaussian, importance)

ALPHAS = [.2, 5, 50, 500, 5000, 50000, 500000, 5000000]
FINAL = [f'Ridge {a}' for a in ALPHAS]+['RidgeCV','Lasso','Debiased Lasso','ElasticNet','Mean','Zero']
OUTCOME = ['Debiased Lasso','RidgeCV']
GRID = [(c,r) for c,r in SETTINGS if r<=1e-5 or r==.1]
METRICS = ['tau_mse','level_mse','po_risk','phi_mse','mu_mse','pred_var','truth_mse']


def ridge_cv(x,y):
    return RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(x,y.T)


def final_models(x,y,matrix,seed):
    """One row of y per DGP and SNR. CV treats the training pseudo-outcomes as fixed."""
    for a in ALPHAS:
        m = Ridge(alpha=a).fit(x,y.T)
        yield m.intercept_,m.coef_,np.full(len(y),a)
    cv = ridge_cv(x,y)
    yield cv.intercept_,cv.coef_,cv.alpha_
    na = np.full(len(y),np.nan)
    for method in ['Lasso','Debiased Lasso','ElasticNet']:
        if method=='Debiased Lasso':
            b,coef = zip(*(gaussian(x,row,matrix,seed) for row in y))
            yield np.asarray(b),np.stack(coef),na
        else:
            cls = Lasso if method=='Lasso' else ElasticNet
            fits = [cls(alpha=.2,max_iter=10000,tol=1e-6,random_state=seed).fit(x,row) for row in y]
            yield np.array([m.intercept_ for m in fits]),np.stack([m.coef_ for m in fits]),na
    for b in [y.mean(1),np.zeros(len(y))]:
        yield b,np.zeros((len(y),x.shape[1])),na


def fold_fit(X,Y,W,truth,tr,te,seed,i):
    s = seed+1000*i
    x,z = X[tr],X[te]
    model = default_model_registry(logistic_C=.001,maxit=10000)['logistic_classifier']
    fit = model['fit'](x,W[tr],seed=s+2)
    e = np.clip(model['predict'](fit,X),.01,.99)
    first,second = moments(x,z,i,seed)
    matrix = node_matrix(x,np.ones(len(x)))
    baseline = X[te,:5].sum(1)/np.sqrt(5)
    truth_te = truth[:,te]
    scores,diag,penalties = [],[],[]
    for method in OUTCOME:
        mu,mu_alpha = [],[]
        for b in (0,1):
            rows = tr[W[tr]==b]
            if method=='RidgeCV':
                fit = ridge_cv(X[rows],Y[:,rows])
                mu.append(fit.predict(X).T)
                mu_alpha.append(fit.alpha_)
            else:
                mu.append(outcome(X,Y,rows,s))
                mu_alpha.append(np.full(len(Y),np.nan))
        mu0,mu1 = mu
        phi = mu1-mu0 + W*(Y-mu1)/e - (1-W)*(Y-mu0)/(1-e)
        mu_err = .5*((mu0[:,te]-baseline)**2+(mu1[:,te]-baseline-truth_te)**2).mean(1)
        for b,coef,alpha in final_models(x,phi[:,tr],matrix,s+3):
            pred = b[:,None]+coef @ z.T
            err = pred-phi[:,te]
            delta = pred-truth_te
            scores.append(importance(coef,err,first,second))
            diag.append(np.column_stack([(delta**2).mean(1),delta.mean(1)**2,(err**2).mean(1),
                ((phi[:,te]-truth_te)**2).mean(1),mu_err,pred.var(1),(truth_te**2).mean(1)]))
            penalties.append(np.stack([*mu_alpha,alpha]))
    return np.stack(scores),np.stack(diag),np.stack(penalties)


def run(seed,q):
    path = Path(f'runs/p{20+q}_{seed}.npz')
    if path.exists():
        return
    t = perf_counter()
    X,Y,W,truth = generate(seed,q)
    keep = [SETTINGS.index(item) for item in GRID]
    cv = StratifiedKFold(2,shuffle=True,random_state=seed)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        fits = [fold_fit(X,Y[keep],W,truth[keep],tr,te,seed,i)
                for i,(tr,te) in enumerate(cv.split(X,W))]
    v,diag,alpha = [np.stack(a) for a in zip(*fits)]
    assert np.isfinite(v).all() and np.isfinite(diag).all()
    msgs = ' | '.join(sorted({str(w.message) for w in notes}))
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,v=v.mean(0),diag=diag.mean(0),alpha=alpha,warnings=msgs,
                        seconds=perf_counter()-t)
    tmp.replace(path)
    print(seed,q,round(perf_counter()-t,2),msgs,flush=True)


if __name__=='__main__':
    from ridge import run as worker
    Path('runs').mkdir(exist_ok=True)
    shuffles()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        Parallel(n_jobs=8,batch_size=1)(delayed(worker)(s,q) for s,q in product(SEEDS,NOISE))
