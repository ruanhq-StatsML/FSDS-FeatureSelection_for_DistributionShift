"""Continuous A2/A3 stress test. Run python FSDS_L2_Path.py from this folder."""
from itertools import product
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from joblib import Parallel, delayed, parallel_config

from CFPerm_AB_DGP import dgp
from Model_registry_class import default_model_registry
from linear_fsds import gaussian, node_matrix, conditional_residuals, importance
from sklearn.model_selection import StratifiedKFold

SEEDS = range(8126000, 8126100)
NOISE = (1000, 100, 0)
SNR = (0., 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, .003, .01, .03, .1)
SUPPORT = {'A2': 5, 'A3': 1}
C_GRID = (1., .1, .01, .001, .0001, None)  # None uses the known propensity
SETTINGS = list(product(SUPPORT, SNR))
METRICS = ['e_rmse','clipped','phi_mse','tau_mse','po_risk']


def generate(seed, noise):
    X, _, W = dgp('N0', seed = seed)
    Z = np.random.default_rng([seed,381]).normal(size = (1000, len(W)))
    Y = np.stack([dgp(case,delta = np.sqrt(r),seed = seed)[1] for case,r in SETTINGS])
    truth = [np.sqrt(r/SUPPORT[case])*X[:,:SUPPORT[case]].sum(1) for case,r in SETTINGS]
    return np.column_stack([X,Z[:noise].T]), Y, W, np.stack(truth)


def shuffles():
    """Same residual permutation indices as the original PermuCATE script."""
    Path('cache').mkdir(exist_ok = True)
    for fold in (0,1):
        path = Path(f'cache/indices_{fold}.npy')
        if path.exists():
            continue
        tmp = path.with_suffix('.tmp.npy')
        ix = np.lib.format.open_memmap(tmp, mode = 'w+', dtype = np.uint16,
                                       shape = (1020, len(SEEDS)+24, 500))
        for j in range(1020):
            base = SEEDS[0] + 1000*fold + 10000*j
            for h in range(ix.shape[1]):
                ix[j,h] = np.random.default_rng(base+h).permutation(500)
        del ix
        tmp.replace(path)


def moments(x, z, fold, seed):
    start = seed-SEEDS[0]
    ix = np.load(f'cache/indices_{fold}.npy', mmap_mode = 'r')
    r = conditional_residuals(x,z)
    first, second = np.empty_like(z), np.empty(x.shape[1])
    for j,v in enumerate(r.T):
        diff = v[ix[j,start:start+25]] - v
        first[:,j], second[j] = diff.mean(0), np.mean(diff*diff)
    return first, second


def outcome(X, Y, rows, seed):
    x = X[rows]
    correction = node_matrix(x, np.ones(len(x)))
    vals, idx = np.unique(Y[:,rows], axis = 0, return_inverse = True)
    fits = [gaussian(x, y, correction, seed) for y in vals]
    return np.stack([a + X @ b for a,b in fits])[idx]


def fit_fold(X, Y, W, truth, tr, te, seed, fold, probabilities = None):
    s = seed + fold*1000
    x, z = X[tr], X[te]
    mu0, mu1 = [outcome(X, Y, tr[W[tr]==b], s) for b in [0,1]]
    first, second = moments(x,z,fold,seed)
    correction = node_matrix(x, np.ones(len(x)))
    if probabilities is None:
        probabilities, iterations = [], []
        for c in C_GRID:
            if c is None:
                raw = np.full(len(W), .5)
                iterations.append(0)
            else:
                model = default_model_registry(logistic_C = c, maxit = 10000)['logistic_classifier']
                fit = model['fit'](x, W[tr], seed = s+2)
                raw = model['predict'](fit, X)
                iterations.append(fit.n_iter_[0])
            probabilities.append(raw)
    else:
        iterations = []
    scores, diag = [], []
    for raw in probabilities:
        e = np.clip(raw, .01, .99)
        phi = mu1-mu0 + W*(Y-mu1)/e - (1-W)*(Y-mu0)/(1-e)
        fits = [gaussian(x, y, correction, s+3) for y in phi[:,tr]]
        beta = np.stack([b for a,b in fits])
        pred = np.array([a for a,b in fits])[:,None] + beta @ z.T
        err = pred - phi[:,te]
        scores.append(importance(beta, err, first, second))
        diag.append(np.column_stack([
            np.full(len(Y), np.sqrt(np.mean((e[te]-.5)**2))),
            np.full(len(Y), np.mean(raw[te]!=e[te])),
            np.mean((phi[:,te]-truth[:,te])**2,axis=1),
            np.mean((pred-truth[:,te])**2,axis=1), np.mean(err**2,axis=1)]))
    return np.stack(scores), np.stack(diag), iterations


def run(seed, noise):
    path = Path(f'results/p{20+noise}_{seed}.npz')
    if path.exists():
        return
    t = perf_counter()
    X, Y, W, truth = generate(seed,noise)
    cv = StratifiedKFold(2, shuffle = True, random_state = seed)
    with warnings.catch_warnings(record = True) as alerts:
        warnings.simplefilter('always')
        folds = [fit_fold(X,Y,W,truth,tr,te,seed,i) for i,(tr,te) in enumerate(cv.split(X,W))]
    scores, diag = [np.mean([a,b],axis=0) for a,b in list(zip(*folds))[:2]]
    assert np.isfinite(scores).all() and np.isfinite(diag).all()
    tmp = path.with_suffix('.tmp.npz')
    notes = ' | '.join(sorted({str(w.message) for w in alerts}))
    np.savez_compressed(tmp, v=scores, diag=diag, seconds=perf_counter()-t, warnings=notes,
                        n_iter=np.array([f[2] for f in folds]))
    tmp.replace(path)
    print(seed, noise, round(perf_counter()-t,2), notes, flush=True)


if __name__ == '__main__':
    from FSDS_L2_Path import run as worker
    shuffles()
    Path('results').mkdir(exist_ok=True)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        Parallel(n_jobs=8,batch_size=1)(delayed(worker)(s,q) for s,q in product(SEEDS,NOISE))
